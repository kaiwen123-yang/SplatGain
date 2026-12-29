"""Selected-ray support lookup, from the same tiles as the writing-view renderer."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
from functools import lru_cache
import torch


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    digest=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    file=Path(os.environ["SG_RUN"])/"tmp"/f"sites-{arch}-{digest}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            part=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,
                            str(src),"-o",str(part)],check=True)
            part.replace(file)
    func=ctypes.CDLL(str(file)).inspect_sites
    func.argtypes=[ctypes.c_int]*7+[ctypes.c_void_p]*9
    func.restype=ctypes.c_int
    return func


def selected(meta,alpha,pixels):
    B,S=pixels.shape
    n=len(alpha)
    w,h,tile=(meta[k]for k in ("width","height","tile_size"))
    keys=("isect_offsets","flatten_ids","means2d","conics","depths")
    x=[meta[k].contiguous()for k in keys]
    assert x[0].numel()==B*((w+tile-1)//tile)*((h+tile-1)//tile)
    assert x[2].numel()==2*B*n and x[3].numel()==3*B*n and x[4].numel()==B*n
    assert n<2**24 and alpha.is_cuda and alpha.ndim==1 and n>0
    out=alpha.new_empty(B,S,10)
    args=(*x,alpha.contiguous(),pixels.contiguous(),out)
    for tensor,kind in zip(args,(torch.int32,torch.int32,torch.float32,torch.float32,
                                  torch.float32,torch.float32,torch.int64,torch.float32),strict=True):
        assert tensor.device==alpha.device and tensor.dtype==kind
    code=extension()(w,h,tile,B,S,n,x[1].numel(),*(v.data_ptr()for v in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("site lookup error "+str(code))
    return out
