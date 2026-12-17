"""Private animation traces in the mocap coordinate system, with no rescaling."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import numpy as np
from experiments.v3b_report import read
from experiments.v3d_track import parse,records,poses


def rigid(points,reference):
    x=points-points.mean(axis=0)
    y=reference-reference.mean(axis=0)
    u,_,v=np.linalg.svd(x.T@y)
    if np.linalg.det(u@v)<0:
        u[:,-1]*=-1
    return x@(u@v)+reference.mean(axis=0)


def paths(a):
    root=a.tum/('rgbd_dataset_freiburg'+a.scene)
    output=a.out/a.scene
    rows=read(output/'tracking.csv')
    times=read(output/'clocks.csv')
    keys=np.asarray([int(r['index']) for r in times if r['arm']=='sg' and int(r['common'])])
    frames=list(records(a.sensors/a.scene))
    times={int(r['id']):r['timestamp'] for r in frames}
    ref=poses(root,times.values())
    real=np.stack([ref[times[i]][:3,3] for i in keys])
    trajectories=dict(reference=real,keys=keys)
    for r in rows:
        arm=r['arm']
        trace=parse(a.source/a.scene/arm,arm,frames)
        for mode in ('issued','final'):
            x=rigid(np.stack([trace[mode][i][:3,3] for i in keys]),real)
            rmse=np.sqrt(np.mean(np.square(x-real).sum(1)))*100
            if abs(rmse-float(r[mode+'_ate_cm']))>1e-7:
                raise ValueError('trajectory visual does not match measurement')
            trajectories[arm+'_'+mode]=x
    np.savez_compressed(output/'paths.npz',**trajectories)
    print(a.scene,len(keys))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    for k,default in [('tum','../data/tum'),('sensors','work/sensors'),('source','work/formal'),('out','work/eval')]:
        p.add_argument('--'+k,type=Path,default=Path(default))
    paths(p.parse_args())
