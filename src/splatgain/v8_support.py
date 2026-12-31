"""Condition a full two-axis tangent covariance on free space in the writing stream."""
import ctypes
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from . import v5_wire as wire
from . import v8_radiance as radiance

METHODS=("unchanged","normal","peak","tensor","mass","isotropic","full","rolled")


def gather(g,t,z,k,lib):
    if z.ndim!=3 or g.ndim!=2 or g.shape[1]!=14 or t.shape!=(len(z),4,4) or len(k)!=4:
        raise ValueError("incompatible source measurements")
    if not g.is_cuda or g.dtype!=torch.float32 or z.dtype!=np.uint16:
        raise ValueError("expected CUDA Gaussian and uint16 depth")
    n,h,w=z.shape
    fn=ctypes.CDLL(str(Path(lib).resolve())).tangent_evidence
    fn.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*4+[ctypes.c_void_p]*5
    fn.restype=ctypes.c_int
    pose=np.ascontiguousarray(np.linalg.inv(t.astype("d"))[:,:3,:],dtype="f")
    values=g.new_empty((len(g),12))
    inputs=[g.contiguous(),torch.as_tensor(pose,device=g.device),
            torch.as_tensor(np.ascontiguousarray(z),device=g.device),g.new_tensor(k),values]
    code=fn(torch.cuda.current_stream(g.device).cuda_stream,n,len(g),w,h,*(a.data_ptr()for a in inputs))
    if code or not torch.isfinite(values).all()or (values[:,8:]>values[:,4:8]).any():
        raise ArithmeticError("invalid signed support")
    return values


def precision(ev):
    """I + summed rank-one penalties on four pairs of antipodal directions."""
    x,y,a,b=(ev[:,8:]/(ev[:,4:8]+4.)).unbind(1)
    return 1.+4.*x+2.*(a+b),2.*(a-b),1.+4.*y+2.*(a+b)


def parameters(g,ev,strength=1.):
    if not 0.<=strength<=1.:
        raise ValueError("invalid support strength")
    u,v,w=precision(ev)
    if strength!=1.:
        u,v,w=1.+strength*(u-1.),strength*v,1.+strength*(w-1.)
    det=u*w-v*v
    if (det<.99999).any()or not torch.isfinite(det).all():
        raise ArithmeticError("invalid inverse covariance")
    a,b=g[:,7:9].unbind(1)
    xx,xy,yy=a*a*w/det,-a*b*v/det,b*b*u/det
    theta=.5*torch.atan2(2.*xy,xx-yy)
    # Keep the in-plane axis label closest to the input convention.
    theta=torch.where(theta>torch.pi/4,theta-torch.pi/2,theta)
    theta=torch.where(theta< -torch.pi/4,theta+torch.pi/2,theta)
    theta=torch.where(v==0.,0.,theta)
    c,s=theta.cos(),theta.sin()
    sx=(c*c*xx+2.*c*s*xy+s*s*yy).clamp_min(1.e-14).sqrt()
    sy=(s*s*xx-2.*c*s*xy+c*c*yy).clamp_min(1.e-14).sqrt()
    change=torch.stack((sx/a,sy/b),1)
    area=det.rsqrt()
    if not torch.allclose(change.prod(1),area,atol=3.e-5,rtol=1.e-5):
        raise ArithmeticError("area check on the tangent covariance failed")
    offset=(ev[:,0]/(ev[:,1]+2.)).clamp(-.035,.035)
    return offset,theta,change,area


def edited(g,params,mode):
    if mode not in METHODS:
        raise ValueError("unexpected support intervention")
    delta,theta,scales,ratio=params
    if mode=="rolled":
        delta,theta,scales,ratio=(x.roll(len(g)//2,0)for x in params)
    y=g.clone()
    r,a,b,c=g[:,3:7].unbind(1)
    if mode in ("normal","full","isotropic","rolled"):
        normal=torch.stack([2*(a*c+r*b),2*(b*c-r*a),1.-2*(a*a+b*b)],1)
        y[:,:3]+=normal*delta[:,None]
    if mode in ("tensor","mass","full","rolled"):
        # Compose the stored world orientation with a local z rotation.
        h=.5*theta
        d,e=h.cos(),h.sin()
        y[:,3:7]=torch.stack([r*d-c*e,a*d+b*e,b*d-a*e,c*d+r*e],1)
        y[:,7:9]*=scales
    if mode=="isotropic":
        y[:,7:9]*=ratio.sqrt()[:,None]
    if mode in ("peak","mass","isotropic","full","rolled"):
        y[:,10]=(g[:,10]/ratio).clamp_max(1.)
    return y


def rewrite(raw,fields,*,directional=True):
    """Modify only centre codes, rotations, widths and alpha. Reuse original bounds."""
    if directional:
        _,length,_=radiance.HEADER.unpack_from(raw)
        start=radiance.HEADER.size
        end=start+length
        data=bytearray(raw[:-32])
    else:
        start,end=0,len(raw)
        data=bytearray(raw)
    loc=start+4
    cut=loc+int.from_bytes(data[start:loc],"little")
    clipped=0
    for lo,hi,item in zip((loc,cut),(cut,end),fields,strict=True):
        values=np.ascontiguousarray(item,dtype="f")
        magic,n,*bounds=wire.HEADER.unpack_from(data,lo)
        if (magic!=wire.MAGIC or n!=len(values)or hi-lo!=wire.HEADER.size+n*20+32 or
            not np.isfinite(values).all() or (values[:,7:10]<=0.).any()):
            raise ValueError("incorrect field extent or content")
        original=wire.decode(raw[lo:hi])
        view=np.frombuffer(data,dtype=wire.TYPE,count=n,offset=lo+wire.HEADER.size)
        x,y=np.asarray(bounds,dtype="d").reshape(2,3)
        p=values[:,:3].astype("d")
        changed=(original[:,:3]!=values[:,:3]).any(1)
        clipped+=int((((p<x)|(p>y)).any(1)&changed).sum())
        view["p"][changed]=np.rint(65535.*np.clip((p[changed]-x)/np.where(y>x,y-x,1.),0.,1.))
        view["s"][:,:2]=values[:,7:9]
        view["rgba"][:,0]=np.rint(values[:,10]*255.)
        # Reuse the checked rotation quantizer, including its canonical quaternion sign.
        rot=np.frombuffer(wire.encode(values),wire.TYPE,n,wire.HEADER.size)["q"]
        changed=(original[:,3:7]!=values[:,3:7]).any(1)
        view["q"][changed]=rot[changed]
        data[hi-32:hi]=sha256(data[lo:hi-32]).digest()
    out=bytes(data)+sha256(data).digest()if directional else bytes(data)
    if len(out)!=len(raw) or (directional and out[end:-32]!=raw[end:-32]):
        raise ValueError("unexpected change to the angular profile")
    return out,clipped
