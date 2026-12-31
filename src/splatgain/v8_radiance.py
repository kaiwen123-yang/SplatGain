"""One optical pass, a directional moment fit and a checked quantized colour update."""
from hashlib import sha256
import ctypes
import struct
import numpy as np
import torch
from torch.nn.functional import normalize

from .v5_wire import decode
from .v8_finish import sealed
from .v8_adjoint import _prepared,_project

HEADER=struct.Struct("<8sQB")
MAGIC=b"SG8DIR01"
SCALE=512.


def encode(base,intercept,coeff):
    """Keep every geometry byte, including the original quantization bounds and quaternion."""
    a=4+int.from_bytes(base[:4],"little")
    left,right=decode(base[4:a]),decode(base[a:])
    n=len(left)+len(right)
    if (intercept.shape!=(n,3) or intercept.dtype!=np.uint8 or coeff.ndim!=3
            or coeff.shape[:2]!=(n,3) or coeff.shape[2] not in (0,1,3)
            or coeff.dtype!=np.int8 or (coeff==-128).any()):
        raise ValueError("invalid colour representation")
    rgb=intercept.astype("f")/255.
    layer=base[:4]+sealed(base[4:a],rgb[:len(left)],True)+sealed(base[a:],rgb[len(left):],True)
    body=HEADER.pack(MAGIC,len(layer),coeff.shape[2])+layer+coeff.tobytes()
    return body+sha256(body).digest()


def unpack(raw):
    if len(raw)<HEADER.size+32 or sha256(raw[:-32]).digest()!=raw[-32:]:
        raise ValueError("bad colour file")
    magic,length,d=HEADER.unpack_from(raw)
    if magic!=MAGIC or d not in (0,1,3) or length<148 or HEADER.size+length+32>len(raw):
        raise ValueError("invalid directional header")
    field=raw[HEADER.size:HEADER.size+length]
    split=4+int.from_bytes(field[:4],"little")
    points=decode(field[4:split]),decode(field[split:])
    n=sum(len(g)for g in points)
    if len(raw)!=HEADER.size+length+n*3*d+32:
        raise ValueError("unmatched direction channels")
    coeff=np.frombuffer(raw,dtype="i1",offset=HEADER.size+length,count=n*3*d).reshape(n,3,d)
    if (coeff==-128).any():
        raise ValueError("invalid coefficient")
    return points,(coeff[:len(points[0])],coeff[len(points[0]):])


def features(p,centre):
    """Unit direction from each primitive toward the camera centre, in world axes."""
    rays=normalize(centre[:,None,:]-p[None,:,:],dim=2,eps=1.e-9)
    return torch.cat([torch.ones_like(rays[:,:,:1]),rays],2)


def moment(p,centre,values):
    """For every point, accumulate [1,d]^T [mass*(1,d), colour gradient]."""
    x=features(p,centre)
    y=torch.cat((values[:,:,3:4]*x,values[:,:,:3]),2)
    return x.permute(1,2,0)@y.transpose(0,1)


def certify(stats,old,byte,code):
    """Evaluate the unregularized quadratic upper bound *after* integer rounding."""
    delta=byte.to(old.dtype)/255.-old
    if not code.shape[2]:
        slope=old.new_zeros((len(old),3,3))
    else:
        slope=(code.to(old.dtype)/SCALE).expand(-1,-1,3)
    x=torch.cat((delta[:,None,:],slope),1)
    return ((stats[:,:,:4]@x-2.*stats[:,:,4:])*x).sum((1,2))


def constant(stats,old):
    mass=stats[:,0,:1]
    proposed=old+.95*stats[:,0,4:]/(mass*1.005+.025)
    byte=(255.*proposed.clamp(0.,1.)).round().byte()
    blank=old.new_zeros((len(old),3,0),dtype=torch.int8)
    score=certify(stats,old,byte,blank)
    take=score<0.
    byte=torch.where(take[:,None],byte,(255.*old).round().byte())
    return byte,blank,score.clamp_max(0.)


def fit(stats,old,channels,penalty=.04):
    if channels not in (0,1,3) or penalty<=0.:
        raise ValueError("expected a nonnegative colour format and a positive penalty")
    original,none,bound=constant(stats,old)
    if not channels:
        return original,none,bound
    mass=stats[:,0,:1]
    mean=stats[:,0,1:4]/mass.clamp_min(1.e-9)
    h=stats[:,1:,1:4]-mass[:,:,None]*mean[:,:,None]*mean[:,None,:]
    g=stats[:,1:,4:]-mean[:,:,None]*stats[:,0:1,4:]
    h=.5*(h+h.transpose(1,2))+torch.diag_embed((penalty*mass+.025).expand(-1,3))
    if channels==1:
        g=g.mean(2,keepdim=True)
    gradient=torch.linalg.solve_ex(h,g,check_errors=False).result
    slope=(.95*gradient).clamp(-127./SCALE,127./SCALE)
    delta=.95*stats[:,0,4:]/(mass*1.005+.025)-(mean[:,None,:]@slope).squeeze(1)
    # Limit a joint change along the segment from the old admissible field. A
    # Euclidean support radius constrains all possible unit viewing directions.
    radius=slope.norm(dim=1)
    upper=(1.-old)/(delta+radius).clamp_min(1.e-10)
    lower=old/(radius-delta).clamp_min(1.e-10)
    frac=torch.minimum(torch.where(delta+radius>0.,upper,1.),
                       torch.where(radius-delta>0.,lower,1.)).clamp(0.,1.)
    if channels==1:
        frac=frac.amin(1,keepdim=True)
    q=((old+frac*delta).clamp(0.,1.)*255.).round().byte()
    coeff=(slope*frac[:,None,:]*SCALE).round()
    limit=torch.minimum(q,255-q).to(old.dtype)*(SCALE/255.)
    if channels==1:
        limit=limit.amin(1,keepdim=True)
    norm=coeff.norm(dim=1)
    keep=torch.where(norm>limit,limit/norm.clamp_min(1.),1.)
    coeff=(coeff*keep[:,None,:]).trunc().to(torch.int8)
    score=certify(stats,old,q,coeff)
    if not torch.isfinite(score).all() or not torch.isfinite(slope).all():
        raise ArithmeticError("non-finite directional solve")
    take=score<bound
    return (torch.where(take[:,None],q,original),coeff*take[:,None,None],
            torch.where(take,score,bound))


def appearance(g,code,centres,mode="live"):
    if code.shape[2]==0 or mode=="flat":
        return g[:,11:14].contiguous()
    slope=code.to(g.dtype)/SCALE
    if mode=="reverse":
        slope=-slope
    elif mode!="live":
        raise ValueError("invalid readout")
    d=features(g[:,:3],centres)[:,:,1:]
    colour=g[None,:,11:14]+torch.einsum("vni,nij->vnj",d,slope)
    return colour.clamp(0.,1.).contiguous()


@torch.no_grad()
def collect(pair,t,k,z,rgb,lib,batch=4,anchored=False):
    """The library must have been compiled with SG_PER_CAMERA, for a view-major [V,N,4] result."""
    if (len(pair)!=2 or not t.is_cuda or t.shape!=(len(z),4,4) or rgb.shape!=(*z.shape,3)
            or rgb.dtype!=torch.uint8 or batch<=0 or not len(z)):
        raise ValueError("invalid calibrated inputs")
    op=ctypes.CDLL(str(lib)).viewwise_adjoint
    op.argtypes=[ctypes.c_void_p]+7*[ctypes.c_int]+12*[ctypes.c_void_p]
    op.restype=ctypes.c_int
    if (z.dtype!=torch.float32 or t.dtype!=torch.float32 or
            any(v.device!=t.device for v in (*pair,z,rgb)) or
            any(v.dtype!=torch.float32 or v.ndim!=2 or v.shape[1]!=14 for v in pair)):
        raise ValueError("invalid optical storage")
    _,h,w=z.shape
    camera=torch.linalg.inv(t)
    intrinsic=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    prepared=[_prepared(g)for g in pair]
    stats=[g.new_zeros((len(g),4,7))for g in pair]
    for begin in range(0,len(t),batch):
        ix=slice(begin,begin+batch)
        views=camera[ix].contiguous()
        mat=intrinsic[None].repeat(len(views),1,1)
        (a,m),(b,n)=[_project(v,views,mat,h,w)for v in prepared]
        common=(*a,*b,z[ix].contiguous(),rgb[ix].contiguous())
        for j,refs in enumerate((m,n)):
            p=pair[j]
            values=p.new_zeros((len(views),len(p),4))
            args=(*refs,values,*common)
            status=op(torch.cuda.current_stream().cuda_stream,len(views),w,h,int(anchored),j,
                      len(p),len(refs[-1]),*(x.data_ptr()for x in args))
            if status:
                raise ArithmeticError("optical Jacobian failure")
            stats[j].add_(moment(p[:,:3],t[ix,:3,3],values))
        del a,b,m,n,common,args,refs,values
    return torch.cat(stats)
