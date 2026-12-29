"""Enforce transparent or opaque front volumes without differentiating through a saturated product."""
import os
from pathlib import Path
import fcntl
import hashlib
import ctypes
import subprocess
from functools import lru_cache
import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"absorb-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            out=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(out)],check=True)
            out.replace(path)
    fn=ctypes.CDLL(str(path)).optical_depth
    fn.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*14
    fn.restype=ctypes.c_int
    return fn


class Absorption(torch.autograd.Function):
    @staticmethod
    def forward(ctx,mu,co,z,op,starts,ids,limit,request,weight,tile):
        batch,h,w=limit.shape
        assert z.ndim==2 and z.shape[0]==batch and z.shape==op.shape
        assert mu.shape==(*z.shape,2) and co.shape==(*z.shape,3)
        assert limit.shape==request.shape==weight.shape and mu.is_cuda
        assert starts.numel()==batch*((h+tile-1)//tile)*((w+tile-1)//tile) and 0<tile<=32
        values=[x.contiguous()for x in (starts,ids,mu,co,z,op,limit,request,weight)]
        assert all(t.device==mu.device and t.dtype==(torch.int32 if j<2 else torch.float32)for j,t in enumerate(values))
        grads=[torch.zeros_like(values[i])for i in (2,3,5)]
        out=limit.new_zeros(limit.shape)
        errno=extension()(batch,h,w,tile,ids.numel(),*(t.data_ptr()for t in (*values,out,*grads)),
                         torch.cuda.current_stream().cuda_stream)
        if errno:
            raise RuntimeError("optical-depth CUDA error "+str(errno))
        ctx.save_for_backward(*grads)
        return out.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx,d):
        x,c,a=ctx.saved_tensors
        return d*x,d*c,None,d*a,None,None,None,None,None,None


def optical_depth(meta,limit,request,weight):
    return Absorption.apply(meta["means2d"],meta["conics"],meta["depths"],meta["opacities"],
                meta["isect_offsets"],meta["flatten_ids"],limit,request,weight,meta["tile_size"])
