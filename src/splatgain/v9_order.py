"""Separate front-to-back range bias from image colour, then apply a source-only map correction."""
import ctypes
from pathlib import Path
import torch
from .v7_observe import render
from .v8_ray_depth import READS,read


def native(path):
    f=ctypes.CDLL(str(Path(path).resolve())).sg_order
    f.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*5+[ctypes.c_void_p]*10
    f.restype=ctypes.c_int
    return f


def reference(alpha,z):
    if not torch.all((alpha>=0.)&(alpha<=1.))or not torch.all(z[...,1:]>=z[...,:-1]):
        raise ValueError("require sorted physical ranges and valid local contributions")
    def weighted(a):
        return (z*a).sum(-1)/a.sum(-1).clamp_min(1.e-10)
    prod=torch.nn.functional.pad(1.-alpha,(1,0),value=1.).cumprod(-1)[...,:-1]
    reverse=torch.nn.functional.pad((1.-alpha).flip(-1),(1,0),value=1.).cumprod(-1)[...,:-1].flip(-1)
    return torch.stack((weighted(alpha*prod),weighted(alpha),weighted(alpha*reverse)),-1)


def alternatives(g,V,K,z,fn):
    g,V,K,z=(a.contiguous()for a in (g,V,K,z))
    n,h,w=z.shape
    if (not g.is_cuda or g.shape!=(len(g),14)or K.shape!=(3,3)or V.shape!=(n,4,4)
        or any(x.dtype!=torch.float or x.device!=g.device for x in (g,V,K,z))):
        raise ValueError("unaligned calibrated field")
    with torch.cuda.device(g.device):
        _,_,meta=render(g,V,K,h,w)
        u,Q,d,offset,ids=(meta[k].contiguous()for k in (
                "means2d","conics","depths","isect_offsets","flatten_ids"))
        assert offset.shape==(n,(h+15)//16,(w+15)//16)and ids.ndim==1 and len(ids)<2**31
        assert u.shape==(n,len(g),2)and Q.shape==(n,len(g),3)and d.shape==(n,len(g))
        assert all(x.dtype==torch.float for x in (u,Q,d))and ids.dtype==offset.dtype==torch.int32
        I=torch.linalg.inv(V).contiguous()
        out=z.new_zeros((n,h,w,8))
        args=(g,I,K,u,Q,d,offset,ids,z,out)
        code=fn(torch.cuda.current_stream(g.device).cuda_stream,n,w,h,len(g),len(ids),
                *(v.data_ptr()for v in args))
        if code:
            raise ArithmeticError("bad order kernel")
        if not torch.isfinite(out).all()or (out[...,:2]-out[...,1:3]).max()>2.e-5:
            raise ArithmeticError("ordering or normalization failed")
        return out


@torch.inference_mode()
def field(cloud,V,K,h,w,ray,fn):
    original=None
    data=None
    for g in cloud:
        z=read(g,V,K,h,w,ray)[0][...,READS.index("band_ray")].contiguous()
        obs=alternatives(g,V,K,z,fn)
        if original is None:
            original,data=z,obs
        else:
            data=torch.where((z>0.)[...,None],obs,data)
            original=torch.where(z>0.,z,original)
    return original,data


def normals(g):
    w,x,y,z=g[:,3:7].unbind(-1)
    return torch.stack([2.*(x*z+w*y),2.*(y*z-w*x),1.-2.*(x*x+y*y)],1)


def accumulate(g,views,K,depth,tag,base,obs,chunk=65536):
    """Pull signed range correction at projected centres back into each tangent plane."""
    result=[]
    V=views
    h,w=base.shape[1:]
    group=torch.arange(2,device=views.device)
    gap=(obs[...,1]-obs[...,0]).clamp(0.,.05)
    for p in g.split(chunk):
        n=normals(p)
        pos=p[:,:3]@V[:,:3,:3].transpose(-1,-2)+V[:,:3,3,None].transpose(-2,-1)
        d=pos[...,2]
        x=(K[0,0]*pos[...,0]/d.clamp_min(.1)+K[0,2]).floor().long()
        y=(K[1,1]*pos[...,1]/d.clamp_min(.1)+K[1,2]).floor().long()
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(d>=.3)&(d<=8.)
        ix=(torch.arange(len(V),device=V.device)[:,None],y.clamp(0,h-1),x.clamp(0,w-1))
        measure=depth[ix]
        z=base[ix]
        q=gap[ix]
        delta=measure-z
        visible=ok&(measure>=.30)&(measure<=8.)&(z>0.)&((d-z).abs()<=.10)&(delta.abs()<=.12)
        axis=(n@V[:,:3,:3].transpose(-1,-2)*pos).sum(-1)/d.clamp_min(.1)
        visible=visible&(axis.abs()>=.30)
        weight=visible.float()/(1.+((d-z)/.05).square())
        bias=axis*q
        raw=axis*delta.clamp(-.05,.05)
        # Per set accumulate five scalar statistics. No query measurement is available.
        signal=torch.stack([weight,weight*bias,weight*raw,weight*q.square(),weight*delta*q],-1)
        result.append(((tag[:,None,None,None]==group[None,None,:,None])*signal[:,:,None]).sum(0))
    return torch.cat(result)


def estimates(moments):
    def terms(values):
        w,x,y,h,g=values.unbind(-1)
        policy=(g/(.0008+h)).clamp(0.,1.4)
        return x/(w+2.),y/(w+2.),policy
    order,direct,gain=terms(moments.sum(1))
    a,_,p=terms(moments[:,0])
    b,_,q=terms(moments[:,1])
    joint=torch.where(a*b>0.,a.sign()*torch.minimum(a.abs(),b.abs())*torch.minimum(p,q),0.)
    return dict(order=order,reverse=-order,direct=direct,measured=gain*order,
                both=joint,misplaced=joint.roll(len(joint)//2,0))


def adjust(g,delta):
    out=g.clone()
    out[:,:3]+=normals(g)*delta[:,None].clamp(-.04,.04)
    return out
