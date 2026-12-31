"""Read one frozen field with several causal rules. No sensor reference is an input."""
import ctypes
from pathlib import Path
import torch
from .v7_observe import render

READS=("expected","ray","median","median_ray","peak","band","band_ray","thin_ray","tempered")


def kernel(lib):
    fn=ctypes.CDLL(str(Path(lib).resolve())).ray_depth
    fn.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*5+[ctypes.c_void_p]*10
    fn.restype=ctypes.c_int
    return fn


@torch.no_grad()
def read(g,views,K,h,w,fn):
    if (g.ndim!=2 or g.shape[-1]!=14 or not len(g) or views.ndim!=3 or views.shape[1:]!=(4,4)
        or not len(views) or K.shape!=(3,3) or not g.is_cuda
        or any(x.device!=g.device or x.dtype!=torch.float32 for x in (g,views,K))):
        raise ValueError("expected a map, pinhole poses and calibrated float32 CUDA arrays")
    g,views,K=g.contiguous(),views.contiguous(),K.contiguous()
    with torch.cuda.device(g.device):
        image,alpha,meta=render(g,views,K,h,w)
        m,Q,d,start,ids=(meta[k].contiguous()for k in
                   ("means2d","conics","depths","isect_offsets","flatten_ids"))
        v=len(views)
        if (start.shape!=(v,(h+15)//16,(w+15)//16) or ids.ndim!=1 or
            any(x.dtype!=torch.float32 for x in (m,Q,d,alpha)) or
            any(x.dtype!=torch.int32 for x in (start,ids)) or
            m.shape!=(v,len(g),2) or Q.shape!=(v,len(g),3)or d.shape!=(v,len(g)) or
            alpha.shape!=(v,h,w,1) or len(ids)>=2**31):
            raise ValueError("unsupported rasterizer storage")
        poses=torch.linalg.inv(views).contiguous()
        dst=g.new_zeros((v,h,w,10))
        args=(g,poses,K,m,Q,d,start,ids,alpha.contiguous(),dst)
        error=fn(torch.cuda.current_stream().cuda_stream,v,w,h,len(g),len(ids),
                 *(x.data_ptr()for x in args))
        if error:
            raise RuntimeError(f"depth read failed ({error})")
        a=alpha[...,0]
        visible=a>=.5
        z=torch.where(visible,image[...,3],0.)
        delta=(dst[...,0]-z).abs()
        gap=(dst[...,9]-torch.where(visible,a,0.)).abs()
        diagnostics=torch.stack([delta.amax(),gap.amax(),delta.double().sum(),gap.double().sum(),
                                 visible.sum(),(delta>.001).sum(),(gap>.001).sum()])
        values=dst[...,:9].contiguous()
        values[...,0]=z
        return values,image[...,:3],a,diagnostics


def combine(old,new,lost):
    z0,c0,a0,stats0=old
    z1,c1,a1,stats1=new
    active=(a1>=.5)&~lost[:,None,None]
    valid=(active|(a0>=.5))&~lost[:,None,None]
    z=torch.where(active[...,None],z1,z0)
    z=torch.where(valid[...,None],z,0.)
    rgb=torch.where(active[...,None],torch.lerp(c0,(c1-.05*(1.-a1[...,None]))/a1[...,None].clamp_min(.5),.35),c0)
    rgb=torch.where(lost[:,None,None,None],0.,rgb)
    stats=torch.cat([torch.maximum(stats0[:2],stats1[:2]),stats0[2:]+stats1[2:]])
    return z, (255.*rgb).clamp(0,255).byte(),stats
