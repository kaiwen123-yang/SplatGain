"""Small deployment-only kernel for the sparse joint colour update."""
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import torch
from .v7_observe import render


@lru_cache(None)
def extension():
    src=Path(__file__).with_name("v7_color.cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"color-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            out=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,
                            str(src),"-o",str(out)],check=True)
            out.replace(path)
    fn=ctypes.CDLL(str(path)).accumulate_rgb
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*12
    fn.restype=ctypes.c_int
    return fn


def correct(g,initial,k,T,pair,step=5):
    d,c=pair
    H,W=d.shape[1:]
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    V=torch.linalg.inv(g.new_tensor(T))
    total=g.new_zeros(len(g),4)
    for i in range(0,len(T),step*6):
        sl=slice(i,i+step*6,step)
        view=V[sl].contiguous()
        base,_,_=render(initial,view,K,H,W)
        est,a,meta=render(g,view,K,H,W)
        tile=meta["tile_size"]
        tensors=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","opacities")]
        tensors.extend([d[sl].contiguous(),c[sl].contiguous(),base.contiguous(),est.contiguous(),a.contiguous(),total])
        for j,t in enumerate(tensors):
            assert t.is_cuda and t.device==g.device and t.dtype==(torch.int32 if j<2 else torch.uint8 if j==6 else torch.float32)
        assert base.shape==est.shape==(len(view),H,W,4)and c.shape==(*d.shape,3)
        assert tensors[4].shape==(len(view),len(g))
        status=extension()(len(view),W,H,tile,tensors[1].numel(),len(g),*(t.data_ptr()for t in tensors),
                          torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError("RGB CUDA error "+str(status))
    return total[:,:3]/(total[:,3:]+1.)
