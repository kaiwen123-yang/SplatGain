"""Read two frozen maps at the very same cameras. Run GOFusion in its own ABI."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.s0_score import RGB,read_ply,to_field,Tiled,file_hash
from experiments.v3c_duel import Watch
from splatgain.real.sequence import Frame
from splatgain.v3.tum import K,pairs,poses,verify_track


def views(root,track=None):
    packets,_=pairs(root)
    truth=poses(root,[t for t,_,_ in packets])
    if track is None:
        if len(packets)!=573 or len(truth)!=573:
            raise ValueError('non-desk readouts require the frozen sensor track')
        origin=truth[packets[0][0]]
        return packets,[np.linalg.solve(origin,truth[t]) for t,_,_ in packets]
    else:
        with track.open() as stream:
            issued=verify_track(packets,list(csv.DictReader(stream)))
        first=next(k for k in issued if packets[k][0] in truth)
        align=issued[first]@np.linalg.inv(truth[packets[first][0]])
    return packets,[align@truth[t] if t in truth else None for t,_,_ in packets]


def frame(root,packets,cameras,i):
    t,_,line=packets[i]
    rec=json.loads(line)
    im=cv2.imread(str(root/rec['rgb']))[:,:,::-1].astype('f')/255.
    z=cv2.imread(str(root/rec['depth']),cv2.IMREAD_UNCHANGED).astype('f')/5000.
    return Frame(str(i),t,K.copy(),cameras[i],im,z)


def splat(model):
    import torch
    from gsplat import rasterization
    from splatgain.v3_map import parameters
    x=parameters(model)
    k=torch.as_tensor(K,dtype=torch.float32,device='cuda').clone()[None]
    k[:,:2,2]+=.5
    @torch.no_grad()
    def draw(view,T):
        Tcw=torch.as_tensor(np.linalg.inv(T),device='cuda',dtype=torch.float32)[None]
        rgb,_,_=rasterization(x['center'],x['quat'],x['log_scale'].exp(),x['opacity_logit'].sigmoid(),
                            x['rgb'],Tcw,k,640,480,packed=False,eps2d=.09,near_plane=.05,
                            render_mode='RGB',backgrounds=k.new_full((1,3),.05))
        return (rgb[0].cpu()*255).clamp(0,255).byte().numpy()
    return draw


def render(a):
    run=a.run
    meta=json.loads((run/'done.json').read_text())
    target=run/'readout'
    if (target/'checked.json').exists():
        return
    target.mkdir(exist_ok=True)
    p=run/'output'
    sg=meta['method']=='sg'
    if sg:
        from splatgain.seedmap import SeedMap
        path=p/'map.npz'
        model=SeedMap.load(path)
        field={k:v.numpy() for k,v in vars(model.field).items()}
        draw=splat(model)
    else:
        path,=(p/'gs/merged').glob('iteration_*/point_cloud.ply')
        cloud=read_ply(path)
        field=to_field(cloud)
        native=RGB(a.bridge)
        native.load(cloud)
        draw=native.render
    if file_hash(path)!=meta['map_sha'] or len(field['center'])!=meta['points']:
        raise ValueError('changed map')
    if a.track and file_hash(a.track)!=meta['track']:
        raise ValueError('changed reference anchor')
    packets,cameras=views(a.root,a.track)
    start=next(i for i,T in enumerate(cameras) if T is not None)
    ref=frame(a.root,packets,cameras,start)
    parity=[]
    if not sg and meta['mode']=='check':
        with (run/'mav0/gt_trajectory.csv').open() as f:
            table=list(csv.reader(f))[1:]
        for j in (0,len(table)//2,len(table)-1):
            v=np.array(table[j][1:],float)
            T=np.eye(4)
            T[:3,:3]=Rotation.from_quat(v[3:7]).as_matrix()
            T[:3,3]=v[:3]
            original=cv2.imread(str(p/f'gs/rendered_rgb/m{j:05}.png'))
            if original is None:
                raise ValueError('missing baseline export')
            parity.append(float(np.abs(draw(ref,T).astype(float)-original[:,:,::-1]).mean()))
        if max(parity)>1.:
            raise ValueError('renderer validation failed')
    for _ in range(10):
        draw(ref,cameras[start])
    monitor=Watch()
    out=np.lib.format.open_memmap(target/'rgb.npy',mode='w+',dtype=np.uint8,shape=(len(packets),480,640,3))
    times=[]
    for i,T in enumerate(cameras):
        if T is None:
            continue
        if i%8==0 and monitor.read()[1]!=1:
            raise RuntimeError('not an exclusive GPU run')
        begin=perf_counter()
        frame_rgb=draw(ref,T)
        ms=1000*(perf_counter()-begin)
        out[i]=frame_rgb
        times.append((i,ms))
    out.flush()
    with (target/'render.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['index','host_rgb_ms'])
        w.writerows(times)
    print('RGB',run.name,len(times),np.percentile([m for _,m in times],[50,95,99]),'parity',parity,flush=True)
    if meta['mode']=='bench' and not a.rgb_only:
        from experiments.v3_map_projection import bounded_field
        engine=Tiled('cuda')
        for i in range(39,len(packets),40):
            if cameras[i] is None:
                continue
            q=frame(a.root,packets,cameras,i)
            limited=bounded_field(field,K,q.pose,q.size)
            for mode,data in [('bounded',limited),('raw',field)]:
                z=engine(data,K,q.pose,q.size)[0][...,5]
                if not np.isfinite(z).all():
                    raise ValueError('nonfinite rendering')
                np.save(target/f'{i}_{mode}.npy',z)
    (target/'checked.json').write_text(json.dumps(dict(sha=meta['map_sha'],parity=parity,
                                                     cameras=len(times)))+'\n')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--bridge',type=Path)
    p.add_argument('--track',type=Path)
    p.add_argument('--rgb-only',action='store_true')
    p.add_argument('--run',type=Path,required=True)
    cv2.setNumThreads(1)
    render(p.parse_args())
