"""Measure pose evidence independently on actual RGB-D writes, never by rendering a scoring query."""
import torch
import torch.nn.functional as F
from .v7_observe import render
from .v7_replenish import camera


def basis(z,k,step):
    """Projection derivatives w.r.t. translation in centimetres and rotation in five milliradians."""
    h,w=z.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing="ij")
    u=(x*step+.5*(step-1)-k[2])/k[0]
    v=(y*step+.5*(step-1)-k[3])/k[1]
    u=u.expand_as(z)
    v=v.expand_as(z)
    inv=1./z.clamp(.3,8.)
    div=z.new_tensor([.01,.01,.01,.005,.005,.005])
    ax=torch.stack([-inv,u*0,u*inv,u*v,-1.-u.square(),v],-1)*div*(k[0]/step)
    ay=torch.stack([u*0,-inv,v*inv,1.+v.square(),-u*v,-u],-1)*div*(k[1]/step)
    az=torch.stack([u*0,v*0,u*0-1.,-z*v,z*u,v*0],-1)*div
    return ax,ay,az


def equation(rendered,alpha,sensor,rgb,k,step,use_color):
    h,w=sensor.shape[-2:]
    def reduce(x):
        return F.avg_pool2d(x[:,None],step,step)[:,0]if step!=1 else x
    def light(x):
        return x[...,0]*.25+x[...,1]*.55+x[...,2]*.20
    z=reduce(rendered[...,3])
    valid=(sensor>=.3)&(sensor<=8.)
    denom=reduce(valid.float())
    d=reduce(sensor*valid)/denom.clamp_min(.02)
    ax,ay,az=basis(z,k,step)
    keep=(z>=.27)&(z<=8.)&(reduce(alpha)>.65)
    keep[:,[0,-1]]=False
    keep[:,:,[0,-1]]=False
    residual=d-z
    device=sensor.device
    def row(x,delta,accept,scale,exact=False):
        dx=.5*(x.roll(-1,2)-x.roll(1,2))
        dy=.5*(x.roll(-1,1)-x.roll(1,1))
        J=-ax*dx[...,None]-ay*dy[...,None]
        if exact:
            J+=az
        # Saturated or spurious contours must not dominate the rigid fit.
        variance=scale**2+.19*(dx.square()+dy.square())+.20*delta.square()
        weight=(accept/variance).sqrt()
        return (torch.cat([J,delta[...,None]],-1)*weight[...,None]).flatten(1,2)
    depth=row(z,residual,keep&(denom>.80)&(residual.abs()<.065+.026*z+.014*step),
              .0075+.002*z.square()+.002*step,True)
    M=depth.transpose(-1,-2)@depth
    if use_color:
        a=reduce(light(rendered))
        b=reduce(light(rgb.float())/255.)
        color=row(a,b-a,keep&((denom<.5)|(residual.abs()<.22)),.032+.002*step)
        M+=.52*(color.transpose(-1,-2)@color)
    assert M.device==device
    return M


def delta_pose(v):
    x=torch.zeros((*v.shape[:-1],4,4),device=v.device,dtype=v.dtype)
    i,j,k=(v[...,3:]*.005).unbind(-1)
    w=torch.stack([i*0,-k,j,k,j*0,-i,-j,i,k*0],-1).unflatten(-1,(3,3))
    # Small-angle series is accurate over the bounded trust region.
    U=w@w
    x[...,:3,:3]=torch.eye(3,device=v.device,dtype=v.dtype)+w+.5*U+U@w/6.+U@U/24.
    x[...,:3,3]=v[...,:3]*.01
    x[...,3,3]=1.
    return x


def components(T):
    R=T[...,:3,:3]
    sx=R[...,2,1]-R[...,1,2]
    sy=R[...,0,2]-R[...,2,0]
    sz=R[...,1,0]-R[...,0,1]
    return torch.cat([T[...,:3,3]*100.,torch.stack([sx,sy,sz],-1)*100.],-1)


def gather(x,ids):
    return x.reshape(len(x),-1,*x.shape[3:])[torch.arange(len(x),device=x.device)[:,None,None],ids.long()]


@torch.no_grad()
def registration(g,k,Q,d,rgb,px,levels,*,steps=(4,2,1),photometric=True,batch=4):
    n,h,w=d.shape
    K,V=camera(k,Q,g)
    assert len(Q)==len(d)and px.size(0)==n
    transform=torch.eye(4,device=g.device)[None].repeat(n,1,1)
    references=[]
    for step in (*steps,0):
        matrices=[]
        for j in range(0,n,batch):
            sl=slice(j,j+batch)
            pose=torch.linalg.inv(transform[sl])@V[sl]
            image,a,_=render(g,pose,K,h,w)
            if step:
                M=equation(image,a[...,0],d[sl],rgb[sl],k,step,photometric)
                matrices.append(M)
            else:
                references.append(gather(torch.cat([image,a],-1),px[sl]))
        if step:
            eq=torch.cat(matrices)
            left=eq[:,:6,:6]
            damp=2.+.005*left.diagonal(dim1=-2,dim2=-1)
            shift=torch.linalg.solve_ex(left+torch.diag_embed(damp),eq[:,:6,6:])[0][...,0]
            transform=transform@delta_pose(shift.clamp(-1.,1.))
    after=torch.cat(references)
    pose=components(transform)
    observed=gather(d,px)
    color=gather(rgb,px).float()/255.
    valid=(observed>=.3)&(observed<=8.)
    f,r=levels[...,2].float(),levels[...,5].float()
    diffs=torch.stack([valid.float(),(observed-f)*valid,(observed-r)*valid,
                      (observed-after[...,3])*valid,after[...,3]-f,after[...,3]-r],-1)
    info=torch.cat([color,after,diffs[...,0:1],(diffs[...,1:]*25.).asinh(),
                   (color-after[...,:3])*6.,(color-levels[...,13:16].float())*6.],-1)
    # Convert per-image curvature to per-ray units for the learned prior.
    strength=eq[:,:6,:6]/(h*w)
    return dict(measurement=info,correction=pose,curvature=strength)

def relative_prior(Q,edges):
    """RGB-D-only relative constraints in the old chart. No privileged first-camera pose."""
    import numpy as np
    from .v7_pose import relative,reliability,assemble
    n=len(Q)
    x=np.zeros((n,6))
    stats=np.zeros((n,6))
    if not len(edges):
        return np.column_stack([x,stats])
    i,j,A,b=relative(Q,edges)
    length=np.linalg.norm(b,axis=-1)
    confidence=reliability(edges)*np.minimum(1.,(6./np.maximum(length,.01))**4)
    for scale in (3.,1.4,.65,.38,.25):
        err=x[i]+(A@x[j,:,None])[...,0]-b
        strength=confidence/np.sqrt(1.+np.square(np.linalg.norm(err,axis=-1)/scale))
        penalty=.055/np.sqrt(1.+np.square(np.linalg.norm(x,axis=-1)/.32))
        S,h=assemble(n,i,j,A,b,strength,penalty)
        x=np.linalg.solve(S,h).reshape(n,6)
    residual=x[i]+(A@x[j,:,None])[...,0]-b
    error=np.linalg.norm(residual,axis=-1)
    for ids in (i,j):
        np.add.at(stats,ids,np.stack([strength,confidence,confidence*length,confidence*error,
                       confidence*(length-error),strength>.1],-1))
    stats[:,2:5]/=np.maximum(.001,stats[:,1:2])
    local=lambda r:np.einsum("nji,nj->ni",Q[:,:3,:3],2.*r)
    return np.column_stack([local(x[:,:3]),local(x[:,3:]),stats])
