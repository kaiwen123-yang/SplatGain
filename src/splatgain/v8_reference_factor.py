"""Condense calibrated RGB-D correspondences into the same physical camera as the competing surfaces."""
import torch

from .v8_bound import action
from .v8_owned_solve import solve


def projection(point,k):
    x,y,z=point.unbind(-1)
    fx,fy,cx,cy=k
    d=z.clamp_min(.15)
    return torch.stack((fx*x/d+cx,fy*y/d+cy),-1)


def sample(images,pixel):
    """Bilinear value, derivative on the current cell and depth support interval."""
    n,h,w,c=images.shape
    x,y=pixel.unbind(-1)
    x0=x.floor().long().clamp(0,w-2)
    y0=y.floor().long().clamp(0,h-2)
    f=(x-x0).clamp(0.,1.)[...,None]
    g=(y-y0).clamp(0.,1.)[...,None]
    i=torch.arange(n,device=x0.device)[:,None]
    p,q=images[i,y0,x0],images[i,y0,x0+1]
    r,s=images[i,y0+1,x0],images[i,y0+1,x0+1]
    values=torch.stack((p[...,0],q[...,0],r[...,0],s[...,0]),-1)
    valid=(x>=0)&(y>=0)&(x<w-1)&(y<h-1)
    dx=q-p+g*(s-r-q+p)
    dy=r-p+f*(s-q-r+p)
    return torch.lerp(torch.lerp(p,q,f),torch.lerp(r,s,f),g),dx,dy,values,valid


def residual(A,B,point,source_light,images,k):
    """e = observed point in A minus sampled depth or intensity. Return J for e(x) ~= e(0)-Jx."""
    relative=A[:,:3,:3].transpose(1,2)@B[:,:3,:3]
    offset=(B[:,:3,3]-A[:,:3,3])[:,None,:]@A[:,:3,:3]
    p=point@relative.transpose(1,2)+offset
    obs,dx,dy,corners,visible=sample(images,projection(p,k))
    x,y,z=p.unbind(-1)
    d=z.clamp_min(.15)[...,None]
    gx=-dx*k[0]/d
    gy=-dy*k[1]/d
    gz=-(gx*x[...,None]+gy*y[...,None])/d
    gz=gz+gz.new_tensor([1.,0.])
    direction=torch.stack((gx,gy,gz),-1)
    local=(direction.flatten(1,2)@relative).reshape_as(direction)
    jac=torch.cat((.04*local,.02*torch.linalg.cross(point[:,:,None,:],local)),dim=-1)
    error=torch.stack((z,source_light),-1)-obs
    spread=corners.amax(-1)-corners.amin(-1)
    valid=visible&(z>.25)&(z<8.5)&(corners.amin(-1)>=.30)&(corners.amax(-1)<=8.)
    valid=valid&(spread<.060+.005*z.square())&(error[...,0].abs()<.12+.012*z.square())
    return error,jac,valid


def reduced(error,J,weight,ridge=2.):
    """Return the squared residual information on [camera, -1], after eliminating one bias per pair."""
    x=torch.cat((J,error[...,None]),-1)
    raw=x.transpose(1,2)@(x*weight[...,None])
    if ridge is None:
        return raw
    if ridge<=0.:
        raise ValueError("positive intercept regularizer required")
    direction=(x*weight[...,None]).sum(1)
    return raw-direction[:,:,None]*direction[:,None,:]/(weight.sum(1)+ridge)[:,None,None]


def factors(start,anchors,live,old,depth,rgb,k):
    """Use transverse non-nomination rows on the same input grid. Pixel counts are normalized by tile."""
    if len(old)<4 or len(live)!=len(start) or torch.isin(old,live).any() or len(old)+len(live)!=len(anchors):
        raise ValueError("disjoint camera groups with four anchors required")
    reference=anchors[old]
    dd=(start[:,None,:3,3]-reference[None,:,:3,3]).square().sum(-1)
    axis=(start[:,None,:3,2]*reference[None,:,:3,2]).sum(-1)
    near=(dd+4.*(1.-axis)).topk(4,largest=False,dim=1).indices
    image=torch.stack((depth,rgb@rgb.new_tensor([.299,.587,.114])),-1)
    h,w=depth.shape[1:]
    y,x=torch.meshgrid(torch.arange(2,h,4,device=live.device),
                       torch.arange(0,w,4,device=live.device),indexing="ij")
    y,x=y.flatten(),x.flatten()
    blocks=(y*8//h)*8+x*8//w
    rays=torch.stack(((x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(x)),1).to(start)
    result=[]
    for b in torch.arange(len(start),device=live.device).split(16):
        ids=old[near[b].flatten()]
        measures=image[live[b]][:,y,x]
        z=measures[...,0]
        xyz=rays[None]*z[...,None]
        err,J,supported=residual(anchors[ids],start[b].repeat_interleave(4,0),
                    xyz.repeat_interleave(4,0),measures[...,1].repeat_interleave(4,0),image[ids],k)
        z=z.repeat_interleave(4,0)
        valid=supported&(z>=.30)&(z<=8.)
        # Four adjacent references can corroborate the same source. Cap each tile's combined mass.
        counts=err.new_zeros((len(b),64))
        counts.scatter_add_(1,blocks[None].expand(len(b),-1),valid.view(len(b),4,-1).float().sum(1))
        norm=counts[:,blocks].clamp_min(8.).repeat_interleave(4,0)
        m=(valid.to(z.dtype)*2.)/norm
        scales=torch.stack(((.015+.002*z.square()).clamp_max(.14),torch.full_like(z,.065)),2)
        q=err/scales
        rows=J/scales[...,None]
        robust=m[:,:,None]/(1.+q.square())
        depth_factor=reduced(q[...,0],rows[:,:,0,:],robust[...,0],None)
        photo_factor=reduced(q[...,1],rows[:,:,1,:],.25*robust[...,1],2.)
        def merge(v):
            f=v.view(len(b),4,7,7).sum(1)
            return .5*(f+f.transpose(1,2))
        result.append((merge(depth_factor),merge(photo_factor),valid.sum(-1).view(len(b),4).sum(1),
                       (counts>=4.).sum(1)))
    values=tuple(torch.cat(t) for t in zip(*result,strict=True))
    if any(not x.isfinite().all() for x in values):
        raise ArithmeticError("non-finite reference-camera information")
    return values


def centered(r,j,w,lam,mu,p,d,lo,hi,M,*,steps=3,movable=True):
    """Shift and whiten D+H in six dimensions. Surface variables and directed influence remain unchanged."""
    if not movable:
        return solve(r,j,w,lam,mu,p,d,lo,hi,steps=steps,movable=False)
    matrix=torch.diag_embed(d)+M[:,:6,:6]
    gradient=M[:,:6,6]
    factor,info=torch.linalg.cholesky_ex(matrix)
    if info.any():
        raise ValueError("non-positive camera information")
    centre=torch.cholesky_solve(gradient[...,None],factor).squeeze(-1)
    jac=torch.linalg.solve_triangular(factor,j.transpose(1,2),upper=False).transpose(1,2)
    result=solve(r-action(j,centre),jac,w,lam,mu,p,torch.ones_like(d),lo,hi,steps=steps)
    v=torch.linalg.solve_triangular(factor.transpose(1,2),result.twist[...,None],upper=True).squeeze(-1)
    constant=.5*(M[:,6,6]-(gradient*centre).sum(-1))
    return result._replace(twist=centre+v,energy=result.energy+constant)


def direct(M,damping=5.):
    if damping<=0.:
        raise ValueError("positive damping required")
    h=M[:,:6,:6]+damping*torch.eye(6,device=M.device,dtype=M.dtype)
    return torch.linalg.solve(h,M[:,:6,6:]).squeeze(-1)
