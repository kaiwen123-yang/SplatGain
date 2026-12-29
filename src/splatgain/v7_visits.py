"""Per-atom witness votes in two disjoint groups of write-only RGB-D images."""
import ctypes
from functools import lru_cache
from pathlib import Path
import fcntl
import os
import subprocess
import hashlib
import torch

COLUMNS=("inside","valid","support","behind","before","clear","nearby","colour","loose","free","appearance","distance")


@lru_cache(maxsize=1)
def extension():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    file=Path(os.environ["SG_RUN"])/"tmp"/f"visits-{arch}-{key}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            temp=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-arch=sm_"+arch,"-Xcompiler=-fPIC",str(src),"-o",str(temp)],check=True)
            temp.replace(file)
    fn=ctypes.CDLL(str(file)).project_visits_cuda
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*8
    fn.restype=ctypes.c_int
    return fn


@torch.inference_mode()
def votes(field,k,T,depth,rgb,partition):
    n,h,w=depth.shape
    data=field.contiguous()
    poses=torch.as_tensor(T,device=field.device,dtype=torch.float32)
    labels=torch.as_tensor(partition,dtype=torch.int32,device=field.device).contiguous()
    camera=torch.linalg.inv(poses).contiguous()
    intrinsic=field.new_tensor(k).contiguous()
    result=field.new_empty(len(data),2,12)
    args=[data,camera,intrinsic,depth.contiguous(),rgb.contiguous(),labels,result]
    if depth.numel()*3>=2**31 or data.numel()>=2**31 or len(data)==0:
        raise ValueError("field, image or batch size unsupported")
    if any(t.device!=field.device or not t.is_cuda for t in args):
        raise TypeError("all arrays must be on one CUDA device")
    if any(t.dtype!=torch.float32 for t in (*args[:4],result))or rgb.dtype!=torch.uint8:
        raise TypeError("expected float32 except for uint8 RGB")
    if data.shape!=(len(data),14)or camera.shape!=(n,4,4)or intrinsic.shape!=(4,)or rgb.shape!=(n,h,w,3):
        raise ValueError("inconsistent calibration or channels")
    if labels.shape!=(n,)or not torch.all((labels==0)|(labels==1))or not (labels==1).any()or not (labels==0).any():
        raise ValueError("expected two nonempty visits")
    code=extension()(len(data),n,h,w,*(x.data_ptr()for x in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("CUDA support projection failure "+str(code))
    return result


def summarize(a):
    inside,valid,hit,cross,occ,through,full,rgb,weak,miss,error,distance=a.unbind(-1)
    assert torch.isfinite(a).all()and a.min()>=0
    assert (valid<=inside).all()and (hit+cross+occ<=valid).all()
    assert (hit<=full).all()and (rgb<=full).all()and (full<=weak).all()
    assert (miss<=cross).all()and (through<=miss).all()
    # A single supporting visit may include the camera that proposed the atom.
    return dict(both=(full>0).all(-1),two_each=(full>=2).all(-1),colour=(rgb>0).all(-1),
           no_support=(full==0).all(-1),seen_twice=(inside>0).all(-1),
           one_clear=(through>0).any(-1),both_clear=(through>0).all(-1),
           opposed=((through>0)&(full==0)).any(-1)&(full>0).any(-1),
           pass_only=((cross>0)&(full==0)).any(-1),verified=(hit>0).all(-1))
