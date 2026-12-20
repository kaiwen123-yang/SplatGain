"""Non-parametric near-view diagnostic. No surface fitting and no image warp."""
import csv
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np

from experiments.v3e_measure import read,FRAMES
from experiments.v3e_paired import support,save
from experiments.v3h_birth import one,report
from splatgain.v3.metrics import ssim
from splatgain.v3i_fusion import pose_cost


def run(frames,sensors,ref,track,views,label,out):
    import lz4.frame as lz
    cv2.setNumThreads(1)
    with (sensors/'list.csv').open() as f:
        allowed={int(r['id']):r['sha'] for r in csv.DictReader(f) if r['map']=='1'}
    with np.load(track) as z:
        poses=dict(zip(z['ids'],z['poses']))
    keys=np.array(sorted(k for k in allowed if k%8==3))
    cameras=np.stack([poses[k] for k in keys])
    X=np.load(views)
    table=[]
    for gap in (0,32):
        total=np.zeros(12)
        near,far=0,0
        structure=[]
        for i in FRAMES:
            if np.isfinite(X[i]).all():
                distance=pose_cost(cameras,X[i])
                idx=np.argmin(np.where(abs(keys-i)>gap,distance,np.inf))
                picked=int(keys[idx])
                if picked in FRAMES or abs(picked-i)<=gap:
                    raise ValueError('invalid source selection')
                near+=int(abs(i-picked)==1)
                far+=int(abs(i-picked)>1280)
                b=lz.decompress((frames/str(picked)).read_bytes())
                if sha256(b).hexdigest()!=allowed[picked]:
                    raise ValueError('input mismatch')
                rgb=np.frombuffer(b,'u1',count=640*480*3).reshape(480,640,3)
                d=np.frombuffer(b,'<u2',offset=640*480*3).reshape(480,640).astype('f')/1000
            else:
                rgb=np.zeros((480,640,3),'u1')
                d=np.zeros((480,640),'f')
            observed=read(ref/str(i),(480,640,3),'u1')
            total+=one(support(read(ref/f'{i}.depth',(480,640),'<u2')),observed,rgb,d)
            structure.append(ssim(rgb.astype('f')/255.,observed.astype('f')/255.))
        stats=report(label,'all','nearest',0,total)
        if stats['valid']!=192565612:
            raise ValueError('wrong reference')
        table.append(dict(**stats,exclude=gap,adjacent=near,distant=far,ssim=np.mean(structure)))
        print(table[-1],flush=True)
    save(out,table)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    for k in ('frames','sensors','ref','track','views'):
        a.add_argument(k,type=Path)
    a.add_argument('label')
    a.add_argument('out',type=Path)
    run(**vars(a.parse_args()))
