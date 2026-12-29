"""Condition old-opacity changes on the derivative of the map coverage threshold."""
import ctypes
import fcntl
import os
import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path
import torch
from .v7_observe import render
from .v7_marginal import score


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"coverage-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            out=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,
                            str(src),"-o",str(out)],check=True)
            out.replace(path)
    fn=ctypes.CDLL(str(path)).coverage
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*11
    fn.restype=ctypes.c_int
    return fn


def critical(g,k,T,depth,step=1):
    V=torch.linalg.inv(g.new_tensor(T[::step]))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    total=g.new_zeros(len(g),8)
    h,w=depth.shape[1:]
    for i in range(0,len(V),8):
        batch=V[i:i+8].contiguous()
        img,alpha,meta=render(g,batch,K,h,w)
        tile=meta["tile_size"]
        z=depth[i*step:(i+8)*step:step].contiguous()
        args=[meta[t].contiguous()for t in ("isect_offsets","flatten_ids","means2d","conics","depths","opacities")]
        args.extend([img.contiguous(),alpha.contiguous(),z,total])
        assert all(t.device==g.device and t.dtype==(torch.int32 if i<2 else torch.float32)for i,t in enumerate(args))
        assert args[4].shape==args[5].shape==(len(batch),len(g))
        assert g.is_cuda and z.shape==(len(batch),h,w)and img.shape==(len(batch),h,w,4)
        status=extension()(len(batch),w,h,tile,args[1].numel(),len(g),*(t.data_ptr()for t in args),
                           torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError("coverage error "+str(status))
    return total*step


def compensation(stats,method):
    sensitivity,seen,vulnerable,unknown,deep,bad,liable,good=stats.unbind(1)
    density=vulnerable/(seen+.2)
    hidden=deep/(vulnerable+.02)
    target=(vulnerable>.06)&(deep>vulnerable*.45)&(bad<.40*vulnerable)
    trust=target&(good+unknown>bad)&(density>.002)
    if method=="all":
        return (vulnerable>.03).float()
    if method=="deep":
        return target.float()
    if method=="care":
        return trust.float()
    if method=="hidden":
        return (target&(unknown>.05)).float()
    if method=="supported":
        return (target&(good>.05)).float()
    if method=="sparse":
        return ((density*30.).clamp(0,1)*hidden*(vulnerable>.02))
    raise ValueError(method)


def adjust(g,alpha,n,stats,budget,*,threshold=.68,method="care",gain=.08,veto=False):
    improve,worse=score(stats)
    rating=improve/(improve+worse+.005)
    support,breach,impact,blank=stats[:,14:].unbind(1)
    old=torch.arange(len(g),device=g.device)<n
    yes=torch.where(old,breach>1.3*support,support>1.6*breach)
    safe=torch.where(old,(stats[:,9]==0)&(stats[:,3]<.035),support>breach)
    rescue=(~old)&(stats[:,8]>0)&(support>breach)
    permitted=((rating>threshold)&yes&safe)|rescue
    lift=compensation(budget,method)*gain
    original=g[:n,10]
    mask=permitted[:n]
    if veto:
        mask=mask&(budget[:,6]<.03)
    p=g.clone()
    p[:n,10]=torch.where(mask,alpha[:n],original+lift*.4*original*(1.-original))
    p[n:,10]=alpha[n:]*permitted[n:]
    return torch.cat([p[:n],p[n:][p[n:,10]*255>.5]])
