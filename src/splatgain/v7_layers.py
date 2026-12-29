"""Per-ray layer-resolved score and its first derivative through the projected scene."""
from pathlib import Path
from functools import lru_cache
import ctypes
import fcntl
import hashlib
import os
import subprocess
import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    file=Path(os.environ["SG_RUN"])/"tmp"/f"layers-{arch}-{key}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            out=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,
                            str(src),"-o",str(out)],check=True)
            out.replace(file)
    fn=ctypes.CDLL(str(file)).likelihood
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*10+[ctypes.c_float]*2+[ctypes.c_void_p]*7
    fn.restype=ctypes.c_int
    return fn


class Score(torch.autograd.Function):
    @staticmethod
    def forward(ctx,uv,co,z,op,rgb,depth,color,weight,starts,ids,tile,coupling,sharp):
        B,H,W=depth.shape
        N=len(rgb)
        assert rgb.shape==(N,3) and uv.shape==(B,N,2) and co.shape==(B,N,3)
        assert op.shape==z.shape==(B,N) and weight.shape==depth.shape and color.shape==(B,H,W,3)
        assert starts.numel()==B*((H+tile-1)//tile)*((W+tile-1)//tile)
        assert 0<=coupling<=1 and sharp>=0 and z.is_cuda
        args=(starts,ids,uv,co,z,op,rgb,depth,color,weight)
        buf=[v.contiguous() for v in args]
        assert all(v.device==z.device and v.dtype==(torch.int32 if j<2 else torch.float32)for j,v in enumerate(buf))
        gradients=[torch.zeros_like(v)for v in buf[2:7]]
        output=depth.new_zeros(depth.shape)
        code=extension()(B,W,H,tile,ids.numel(),N,*(v.data_ptr()for v in buf),coupling,sharp,
                        output.data_ptr(),*(v.data_ptr()for v in gradients),torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError("layer likelihood CUDA error "+str(code))
        ctx.save_for_backward(*gradients)
        return output.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        return tuple(g*grad for g in ctx.saved_tensors)+(None,)*8


def layer_score(meta,rgb,depth,color,weight,*,coupling=.33,sharp=.5):
    return Score.apply(meta["means2d"],meta["conics"],meta["depths"],meta["opacities"],
         rgb,depth,color,weight,meta["isect_offsets"],meta["flatten_ids"],meta["tile_size"],coupling,sharp)
