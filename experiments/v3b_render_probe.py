"""Pair CPU-quaternion and covariance paths on the very same final field."""
from pathlib import Path
from argparse import ArgumentParser
from time import perf_counter
import numpy as np
import torch
from experiments.v3b_stream import renderer
from experiments.v3_bench import pairs, setup, read, save, observation, verify_track
from splatgain.seedmap import SeedMap


def run(a):
    setup()
    seq,_=pairs(a.root)
    poses=verify_track(seq,read(a.folder/'track.csv'))
    m=SeedMap.load(a.folder/'map.npz')
    views=[observation(a.root,seq[k],poses[k]) for k in sorted(poses)[::8]]
    calls={}
    for a.renderer in ('gsplat','covariance'):
        calls[a.renderer]=renderer(a)
    records=[]
    for j in range(-2,a.count):
        view=views[(j*len(views))//a.count]
        images={}
        times={}
        for name in list(calls)[::1 if j%2 else -1]:
            torch.cuda.synchronize()
            t=perf_counter()
            images[name]=calls[name](m,view)
            torch.cuda.synchronize()
            times[name+'_ms']=1000*(perf_counter()-t)
        if j>=0:
            diff=np.abs(images['gsplat']-images['covariance'])
            if not np.isfinite(diff).all():
                raise ValueError('nonfinite outputs')
            records.append(dict(index=view.uid,points=len(m.counts),**times,
                                rgb_mae=diff[...,:3].mean(),moment_mae=diff[...,3].mean(),
                                alpha_mae=diff[...,4].mean(),max_error=diff.max()))
    save(a.output,records)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('root','folder','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
