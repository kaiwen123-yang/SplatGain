"""Point-count ablation. Deterministic spatial thinning, including appearance splats."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import numpy as np
from splatgain.v3i_fusion import local,project


def interleave(x):
    y=np.asarray(x,dtype=np.uint32)&0xffff
    for n,mask in [(8,0x00ff00ff),(4,0x0f0f0f0f),(2,0x33333333),(1,0x55555555)]:
        y=(y|(y<<n))&mask
    return y


def choose(center,T,K,factor=8):
    if factor<1 or not isinstance(factor,int):
        raise ValueError('invalid thinning factor')
    n=len(center)//factor
    if not n:
        return np.empty(0,np.int64)
    uv=project(local(center,T),K)
    u,v=np.clip(np.rint(uv),0,65535).astype('u4').T
    order=np.argsort(interleave(u)|(interleave(v)<<1),kind='stable')
    ranks=((np.arange(n)+.5)*len(center)/n).astype(int)
    return np.sort(order[ranks])


def thin(source,dest,K):
    with np.load(source) as z:
        off,cams=z['offsets'],z['anchors']
        xyz=z['center']
        if len(off)!=len(cams)+1 or off[-1]!=len(xyz):
            raise ValueError('layer shape')
        keep=[a+choose(xyz[a:b],T,K) for T,a,b in zip(cams,off[:-1],off[1:],strict=True)]
        selected=np.concatenate(keep)
        result=dict(center=xyz[selected],anchors=cams,offsets=np.r_[0,np.cumsum([len(v) for v in keep])])
        del xyz
        for key in ('quat','log_scale','rgb','opacity_logit','counts'):
            if key in z.files:
                result[key]=z[key][selected]
    result['log_scale'][:,:2]+=.5*math.log(8.)
    with dest.open('xb') as f:
        np.savez(f,**result)
    return len(selected)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('directory','intrinsics','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    K=np.load(a.intrinsics)
    a.out.mkdir(parents=True,exist_ok=False)
    g=thin(a.directory/'evidence/field.npz',a.out/'field.npz',K)
    b=thin(a.directory/'background.npz',a.out/'background.npz',K)
    if g+b>2020025:
        raise ValueError('over original GOFusion point count')
    info=dict(geometry=g,colour=b,total=g+b,ratio=8)
    (a.out/'done.json').write_text(json.dumps(info))
    print(info)
