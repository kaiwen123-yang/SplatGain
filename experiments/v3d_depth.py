"""Geometric audit of a sealed system. The two sets of camera coordinates are distinct."""
from argparse import ArgumentParser
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.v3c_lens import views,read_ply,to_field,Tiled,file_hash
from experiments.v3_map_projection import bounded_field
from splatgain.v3.tum import K


def depth_job(arg):
    folder,cams,device=arg
    meta=json.loads((folder/'done.json').read_text())
    model=folder/'output'
    if meta['arm']=='sg':
        path=model/'map.npz'
        with np.load(path,allow_pickle=False) as archive:
            data={k:archive[k] for k in ('center','ids','log_scale','orientation','opacity_logit','rgb')}
    else:
        path,=(model/'gs/merged').glob('iteration_*/point_cloud.ply')
        data=to_field(read_ply(path))
    if file_hash(path)!=meta['sha'] or len(data['ids'])!=meta['points']:
        raise ValueError('map changed')
    engine=Tiled(device)
    out=folder/'z'
    out.mkdir(exist_ok=True)
    for i,pose in cams:
        path=out/f'{i}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as v:
                if str(v['sha'])!=meta['sha'] or not np.array_equal(v['pose'],pose):
                    raise ValueError('changed camera or map in resume')
            continue
        limited=bounded_field(data,K,pose,(480,640))
        image=engine(limited,K,pose,(480,640))[0]
        hit=image[...,5]>0
        mean=np.divide(image[...,3],image[...,4],where=hit,out=np.zeros_like(image[...,4]))
        raw=engine(data,K,pose,(480,640))[0][...,5]
        if not (np.isfinite(raw).all() and np.isfinite(image).all() and np.array_equal(mean>0,hit)):
            raise ValueError('invalid depth')
        temp=out/f'{i}.tmp.npz'
        np.savez(temp,sha=meta['sha'],pose=pose,depth=image[...,5],moment=mean,raw=raw)
        temp.replace(path)
    return len(cams)


def audit(root,folder,arms,device,workers):
    Tiled(device)
    jobs=[]
    for arm in arms:
        path=folder/arm
        meta=json.loads((path/'done.json').read_text())
        if file_hash(path/'track.csv')!=meta['track']:
            raise ValueError('changed trajectory')
        packets,cameras=views(root,path/'track.csv')
        valid=[(i,cameras[i]) for i in range(39,len(packets),40) if cameras[i] is not None]
        for n in range(workers):
            if valid[n::workers]:
                jobs.append((path,valid[n::workers],device))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        total=sum(pool.map(depth_job,jobs))
    print('depth views',total,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--arms',nargs='+',default=['sg','stereo'])
    p.add_argument('--tum',type=Path,default=Path('../data/tum'))
    p.add_argument('--out',type=Path,default=Path('work/eval'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    audit(a.tum/('rgbd_dataset_freiburg'+a.scene),a.out/a.scene,a.arms,a.device,a.workers)
