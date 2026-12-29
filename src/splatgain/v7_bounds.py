"""Conditional two-layer feasibility for the ordinary opacity-normalized depth readout."""
import os
import ctypes
import fcntl
import hashlib
import subprocess
from pathlib import Path
from functools import lru_cache
import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"bounds-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            part=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(part)],check=True)
            part.replace(path)
    fn=ctypes.CDLL(str(path)).splat_bounds
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*13
    fn.restype=ctypes.c_int
    return fn


def call(values,tile,derivative,aux):
    off,ids,mu,co,z,op,cut=values
    B,H,W=cut.shape
    status=extension()(B,W,H,tile,ids.numel(),int(derivative),*(v.data_ptr()for v in values),
                        *(v.data_ptr()if v is not None else None for v in aux),torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("two-layer rendering error "+str(status))


class Separate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,mu,co,z,op,starts,ids,cut,tile):
        b,h,w=cut.shape
        assert z.is_cuda and z.ndim==2 and z.shape[0]==b and op.shape==z.shape
        assert mu.shape==(*z.shape,2) and co.shape==(*z.shape,3)
        assert starts.numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)and 0<tile<=32
        values=[t.contiguous()for t in (starts,ids,mu,co,z,op,cut)]
        assert all(t.device==z.device and t.dtype==(torch.int32 if i<2 else torch.float32)for i,t in enumerate(values))
        result=z.new_zeros(b,h,w,4)
        call(values,tile,False,(result,None,None,None,None))
        ctx.save_for_backward(*values)
        ctx.tile=tile
        tau,F,B,R=result.unbind(-1)
        ctx.mark_non_differentiable(F,B,R)
        return tau,F,B,R

    @staticmethod
    @once_differentiable
    def backward(ctx,dt,*unused):
        values=ctx.saved_tensors
        grads=[torch.zeros_like(values[k])for k in (2,3,5)]
        call(values,ctx.tile,True,(None,dt.contiguous(),*grads))
        return grads[0],grads[1],None,grads[2],None,None,None,None


def separate(meta,cut):
    return Separate.apply(meta["means2d"],meta["conics"],meta["depths"],meta["opacities"],
           meta["isect_offsets"],meta["flatten_ids"],cut.float(),meta["tile_size"])


def bounds(F,B,R,target,tolerance,*,coverage=.5):
    """Exact interval conditional on fixed F < R and B > 0. No extension outside this domain."""
    if not 0.<coverage<1.:
        raise ValueError("coverage must be in (0, 1)")
    lo,hi=target-tolerance,target+tolerance
    domain=(F>0)&(R>F)&(B>0)&(B<=1)&(hi>F)&(lo<=R)&(tolerance>0)
    amin=((coverage-B)/(1.-coverage)).clamp_min(0.)
    floor=torch.maximum(amin,B*(R-hi)/(hi-F).clamp_min(1.e-8))
    ceiling=torch.where(lo>F,B*(R-lo)/(lo-F).clamp_min(1.e-8),torch.full_like(F,torch.inf))
    feasible=domain&(ceiling>=floor)
    zeros=torch.zeros_like(F)
    return torch.where(feasible,floor.log1p(),zeros),torch.where(feasible,ceiling.clamp_min(0.).log1p(),zeros),feasible


def combined(tau,F,B,R):
    T=(-tau).exp()
    a=(1-T)+T*B
    return ((1-T)*F+T*B*R)/a.clamp_min(1.e-8),a


def cost(tau,floor,ceiling,ok):
    # Stop gradients through the changing support and the layer-conditioned depths.
    delta=(tau-ceiling).relu()+(floor-tau).relu()
    return (torch.sqrt(delta.square()+.16)-.4)*ok
