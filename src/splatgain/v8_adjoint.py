"""Transport RGB residuals on the *same* fixed optical paths as the inference renderer."""
from pathlib import Path
import ctypes

import torch


def _library(path):
    func = ctypes.CDLL(str(Path(path).resolve())).rgb_adjoint
    func.argtypes = [ctypes.c_void_p]+7*[ctypes.c_int]+12*[ctypes.c_void_p]
    func.restype = ctypes.c_int
    return func


def _prepared(field):
    return tuple(x.contiguous() for x in
                 (field[:,:3],field[:,3:7],field[:,7:10],field[:,10],field[:,11:14]))


def _project(g, views, K, h, w):
    import gsplat
    out, alpha, meta = gsplat.rasterization(
        *g,views,K,w,h,packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED",
        backgrounds=views.new_full((len(views),3),.05),tile_size=16)
    m, s, starts, ids = (meta[k]for k in ("means2d","conics","isect_offsets","flatten_ids"))
    n = len(g[0])
    if (m.shape!=(len(views),n,2) or s.shape!=(len(views),n,3) or
        starts.shape!=(len(views),(h+15)//16,(w+15)//16) or ids.ndim!=1 or
        any(v.dtype!=torch.int32 for v in (starts,ids)) or
        any(v.dtype!=torch.float32 for v in (m,s,out,alpha)) or
        out.shape!=(len(views),h,w,4) or alpha.shape!=(len(views),h,w,1) or len(ids)>=2**31):
        raise ValueError("unsupported projection layout")
    data = tuple(v.contiguous()for v in (m,s,g[3],starts,ids))
    return (out.contiguous(),alpha.contiguous()), data


@torch.no_grad()
def transport(clouds, t, k, z, rgb, lib, *, anchored=True, batch=2):
    """A single simultaneous colour step. Depth is mm and RGB is uint8."""
    if (len(clouds)!=2 or t.ndim!=3 or t.shape[1:]!=(4,4) or not t.is_cuda or len(t)==0 or
        len(k)!=4 or z.ndim!=3 or len(z)!=len(t) or rgb.shape!=(*z.shape,3) or batch<=0 or
        any(g.ndim!=2 or g.shape[1]!=14 or not len(g)for g in clouds) or
        rgb.dtype!=torch.uint8 or any(x.dtype!=torch.float32 for x in (*clouds,t,z)) or
        any(x.device!=t.device for x in (*clouds,z,rgb))):
        raise ValueError("invalid optical input")
    op = _library(lib)
    _,h,w = z.shape
    with torch.cuda.device(t.device):
        stream = torch.cuda.current_stream().cuda_stream
        K = t.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
        inv = torch.linalg.inv(t).contiguous()
        packed = [_prepared(g) for g in clouds]
        total = [v.new_zeros((len(v),4))for v in clouds]
        for i in range(0,len(t),batch):
            ix = slice(i,i+batch)
            views = inv[ix]
            Ks = K[None].repeat(len(views),1,1)
            (a,first),(b,second) = [_project(g,views,Ks,h,w)for g in packed]
            common = (*a,*b,z[ix].contiguous(),rgb[ix].contiguous())
            for j,m in enumerate((first,second)):
                code = op(stream,len(views),w,h,int(anchored),j,len(total[j]),len(m[-1]),
                          *(q.data_ptr()for q in (*m,total[j],*common)))
                if code:
                    raise RuntimeError(f"native optical transport failed ({code})")
            del a,b,first,second,m,common
        out = []
        for g,v in zip(clouds,total,strict=True):
            den = v[:,3:4]
            if not (torch.isfinite(v).all() & (den>=0).all()):
                raise ValueError("invalid colour support")
            damp = (.08 if anchored else .005)*den+.025
            out.append((g[:,11:14]+.95*(v[:,:3]/(den+damp))).clamp(0.,1.))
    return out
