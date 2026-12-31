"""Map a measurement with its own camera, and compare it to an earlier surface at the same pixel."""
import torch
from torch.nn.functional import normalize
from .v8_groups import descriptor,representative
from .v8_witness import camera_set
from .v8_write_pose import perturb

GROUP=128


def world(normal):
    v=torch.where(normal[:,2:]<0,-normal,normal)
    x,y,z=v.unbind(1)
    return normalize(torch.stack((1.+z,-y,x,torch.zeros_like(z)),1),dim=1)


def lift(cameras,owner,centre,normal):
    selected=cameras[owner]
    r=selected[:,:3,:3]
    point=(r@centre[...,None]).squeeze(-1)+selected[:,:3,3]
    direction=(r@normal[...,None]).squeeze(-1)
    return point,world(direction)


def lattice(t,k,z,c):
    """One physical sample per valid four-pixel cell. Return the sensor owner for every sample."""
    fx,fy,cx,cy=k
    h,w=z.shape[1:]
    rows,cols=h//4,w//4
    y,x=torch.meshgrid(2+4*torch.arange(rows,device=z.device),2+4*torch.arange(cols,device=z.device),indexing="ij")
    depth=z[:,y,x]
    owner,j,i=torch.where((depth>=300)&(depth<=8000))
    d=depth[owner,j,i].float()*.001
    u,v=x[j,i],y[j,i]
    ray=torch.stack(((u-cx)/fx,(v-cy)/fy,torch.ones_like(d)),1)
    diff=torch.stack((z[owner,v,u+1]-z[owner,v,u-1],z[owner,v+1,u]-z[owner,v-1,u]),1)*.0005
    slope=-diff*d.new_tensor([fx,fy])/d[:,None]
    slope=slope*(diff.abs().amax(1)<.04)[:,None]
    normal=normalize(torch.cat([slope,1.-(ray[:,:2]*slope).sum(1,keepdim=True)],1),dim=1)
    centre=ray*d[:,None]
    p,q=lift(t,owner,centre,normal)
    size=(.006+1.92*d/fx).clamp(.004,.09)
    scales=torch.stack([size,size,.2*size],1)
    field=torch.cat([p,q,scales,torch.full_like(size[:,None],.63),c[owner,v,u].float()/255.],1)
    ids=owner.new_full((len(t),rows*cols),-1)
    ids[owner,j*cols+i]=torch.arange(len(owner),device=t.device)
    return field,ids,owner,centre,normal,ray


def equation(point,normal,ray):
    """Intersection depth and left-camera derivative for a fixed world plane."""
    denom=(normal*ray).sum(-1)
    scale=torch.where(denom.abs()>=.20,denom,torch.ones_like(denom))
    n=normal/scale[...,None]
    z=(point*n).sum(-1)
    J=torch.cat((.04*n,.02*torch.linalg.cross(z[...,None]*ray,n)),-1)/.06
    return z,J,denom.abs()>=.20


def evidence(g,t,k,z,c,tag,owner,query):
    """Two checks on each side, excluding both the point's own camera and the current exposure."""
    def chunk(ids):
        p=g[ids,:3]
        check=camera_set(p,t,tag,4).reshape(len(ids),2,4)
        drop=(check==owner[ids,None,None])|(check==query[ids,None,None])
        ranking=torch.arange(4,device=g.device)+8*drop
        keep=check.gather(2,ranking.topk(2,largest=False,sorted=True).indices).reshape(len(ids),4)
        assert not ((keep==owner[ids,None])|(keep==query[ids,None])).any()
        m=t[keep]
        xyz=((p[:,None,None,:]-m[:,:,None,:3,3])@m[:,:,:3,:3]).squeeze(2)
        x,y,h=xyz.unbind(-1)
        u=(k[0]*x/h.clamp_min(.1)+k[2]).round().long()
        v=(k[1]*y/h.clamp_min(.1)+k[3]).round().long()
        H,W=z.shape[1:]
        valid=(h>.20)&(u>=0)&(v>=0)&(u<W)&(v<H)
        u,v=u.clamp(0,W-1),v.clamp(0,H-1)
        d=z[keep,v,u].float()*.001
        rgb=c[keep,v,u].float()/255.
        valid=valid&(d>=.30)&(d<=8.)
        eps=(.025+.006*h.square()).clamp(.03,.16)
        diff=d-h
        yes=valid&(diff.abs()<=eps)
        weight=yes.float()/(1.+(diff/eps).square())
        pos=weight.sum(1)
        free=(valid&(diff>eps)).float().sum(1)
        both=weight.reshape(-1,2,2).sum(-1).amin(1)
        color=(rgb*weight[...,None]).sum(1)/pos[:,None].clamp_min(.001)
        vec=(p[:,None]-m[:,:,:3,3])/h.clamp_min(.15)[...,None]
        move=(vec*(weight*diff)[...,None]).sum(1)/(1.+pos[:,None])
        noise=(weight*(color[:,None]-rgb).abs().mean(-1)).sum(1)/pos.clamp_min(.001)
        raw=torch.cat([pos[:,None],free[:,None],both[:,None],color,move,
                       move.new_zeros((len(ids),4)),noise[:,None]],1)
        feat=descriptor(g[ids],raw)
        mass=1.+pos+free
        extra=torch.stack([pos/mass,free/mass,both*.5,(valid&~yes).float().mean(1),
                           mass.log()/5.,(weight*diff.abs()).sum(1)/mass/.06],1)
        return torch.cat((feat,extra),1)
    return torch.cat([chunk(idx)for idx in torch.arange(len(g),device=g.device).split(4096)])


def pack(data):
    """Each active image has exactly one motion variable. Unobservable images retain their input."""
    old,live,global_ids,z,c,k=data
    t,layer,owners,normals=old
    start,extra,table,owner,centre,normal,rays=live
    fx,fy,cx,cy=k
    height,width=z.shape[1:]
    entries=[]
    generator=torch.Generator(device=z.device).manual_seed(1513)
    for camera,pose in enumerate(start):
        a,mask,p=representative(layer,pose,k,height,width,4)
        b=table[camera].clamp_min(0)
        q=rays[b]
        old_x=(layer[a,:3]-pose[:3,3])@pose[:3,:3]
        n=normals[a]@pose[:3,:3]
        z0,j,allowed=equation(old_x,n,q)
        measured=centre[b,2]
        good=mask&(table[camera]>=0)&allowed&(z0>.25)&(z0<=8.5)
        idx,=torch.where(good)
        if len(idx)<GROUP:
            continue
        idx=idx[torch.randperm(len(idx),generator=generator,device=z.device)[:GROUP]]
        x=(q[idx,0]*fx+cx)
        y=(q[idx,1]*fy+cy)
        delta=(p[a[idx],:2]-torch.stack([x,y],1))/4.
        f=torch.cat([z0[idx,None]/4.,extra[b[idx],11:],delta,(n[idx,:2]*.5)],1)
        residual=((measured[idx]-z0[idx])/.06).clamp(-10.,10.)
        entries.append(dict(ids=torch.stack([a[idx],b[idx]],1),camera=torch.full_like(idx,camera),
            r=residual,j=j[idx],slope=(n[idx]*q[idx]).sum(-1),raw=f))
    if not entries:
        raise ValueError("no camera with sufficient overlapping surface support")
    packet={key:torch.stack([v[key]for v in entries])for key in entries[0]}
    i,j=global_ids
    tag=torch.zeros(len(z),device=z.device,dtype=torch.long)
    tag[j]=1
    transforms=torch.empty((len(z),4,4),device=z.device,dtype=t.dtype)
    transforms[i],transforms[j]=t,start
    take=packet["ids"].flatten(0,1)
    camera=j[packet["camera"].flatten()]
    sides=[]
    for g,born,ix in ((layer,i[owners],take[:,0]),(extra,j[owner],take[:,1])):
        v=evidence(g[ix],transforms,k,z,c,tag,born[ix],camera)
        sides.append(v.reshape(len(entries),GROUP,-1))
    packet["x"]=torch.cat((sides[0][...,:20],sides[1][...,:20],packet.pop("raw")),-1)
    packet["observed"]=torch.stack([v[...,20:]for v in sides],-2)
    packet["b"]=packet["r"].clone()
    packet["normal"]=normals[take[:,0]].reshape(len(entries),GROUP,3)
    assert packet["x"].shape[-1]==48 and torch.isfinite(packet["j"]).all()
    return dict(a=layer,b=extra,pose=start,owner=owner,centre=centre,normal=normal,packet=packet)


@torch.no_grad()
def paired(t,k,z,c,tag,seed):
    i,=torch.where(tag==0)
    j,=torch.where(tag==1)
    assert min(len(i),len(j))>=4 and len(i)+len(j)==len(z)
    old,_,owners,_,n,_=lattice(t[i],k,z[i],c[i])
    normals=(t[i][owners,:3,:3]@n[...,None]).squeeze(-1)
    inputs=[]
    for start in (t[j],perturb(t[j],seed=seed)):
        field,ids,owner,centre,normal,rays=lattice(start,k,z[j],c[j])
        inputs.append(pack(((t[i],old,owners,normals),(start,field,ids,owner,centre,normal,rays),(i,j),z,c,k)))
    assert torch.equal(inputs[0]["owner"],inputs[1]["owner"])
    assert torch.equal(inputs[0]["centre"],inputs[1]["centre"])
    return tuple(inputs)
