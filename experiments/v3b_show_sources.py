"""Extract private, measured assets for the phase-two film. Never used in training."""
import argparse
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np
from experiments.v3_map_seed import arrays,read,setup,SeedMap
from splatgain.v3.tum import pairs,poses,verify_track
from splatgain.v3b_map_projection import BoundedTiled


def align(x,y):
    a,b=x-x.mean(0),y-y.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    if np.linalg.det(u@vt)<0:
        u[:,-1]*=-1
    return a@(u@vt)+y.mean(0)


def movie(path,frames,width):
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-s',str(width)+'x480','-pix_fmt','bgr24',
         '-r','24','-i','-','-an','-c:v','libx264','-threads','2','-crf','14','-pix_fmt','yuv420p',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for im in frames:
            if im.shape!=(480,width,3) or im.dtype!=np.uint8:
                raise ValueError('unexpected camera')
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoder failed')


def grab(a):
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    scene='1_desk2' if a.part!='room' else '1_room'
    root=a.tum/('rgbd_dataset_freiburg'+scene)
    seq,_=pairs(root)
    def image(i):
        return cv2.imread(str(root/json.loads(seq[i][2])['rgb']))
    if a.part=='maps':
        # Only the held views go into reported scores. In-between views are for playback.
        gt=poses(root,[r[0] for r in seq])
        path=a.work/'map/desk2_R5'
        plots={k:arrays(SeedMap.load(path/k/'end.npz')) for k in ('direct','review')}
        expected={(int(r['index']),r['arm']):r for r in read(path/'score_bounded_end.csv')}
        engine=BoundedTiled('cuda')
        def frames():
            for i in range(199,440):
                t,_,line=seq[i]
                pose=np.linalg.solve(gt[seq[0][0]],gt[t])
                data=json.loads(line)
                panels=[image(i)]
                for name,model in plots.items():
                    im=engine(model,np.array(data['K']),pose,(480,640))[0]
                    panels.append(np.rint(255*np.clip(im[...,:3],0,1)).astype('uint8')[...,::-1])
                    if (i,name) in expected:
                        z=cv2.imread(str(root/data['depth']),cv2.IMREAD_UNCHANGED).astype('f')/5000.
                        hit=(z>0)&(im[...,5]>0)
                        r=expected[i,name]
                        if int(r['hit'])!=hit.sum() or int(r['far'])!=(hit&(im[...,5]>z.astype(float)+.10)).sum():
                            raise ValueError((i,name,'depth ledger mismatch'))
                if i%40==39:
                    print('checked',i,flush=True)
                yield np.hstack(panels)
        movie(out/'maps.mp4',frames(),1920)
        return
    first=verify_track(seq,read(a.old/scene/'C7/track.csv'))
    now=verify_track(seq,read(a.work/'track'/scene/'full/track.csv'))
    ids=np.array(sorted(now))
    if len(now)!=sum(i%40!=39 for i in range(len(seq))):
        raise ValueError('new output missing')
    data=dict(ids=ids,previous=np.isin(ids,list(first)),path=np.stack([now[i][:3,3] for i in ids]))
    if a.part=='room':
        truth=poses(root,[seq[i][0] for i in ids])
        reference=np.stack([truth[seq[i][0]][:3,3] for i in ids])
        data.update(reference=reference,old=align(np.stack([first[i][:3,3] for i in ids]),reference),
                    new=align(data['path'],reference))
        indices=ids[np.rint(np.linspace(0,len(ids)-1,240)).astype(int)]
    else:
        indices=ids[(ids>=90)&(ids<=365)]
        source=a.work/'system'/scene/'geo'
        meta,=read(source/'done.csv')
        model=SeedMap.load(source/'map.npz')
        if model.fingerprint!=meta['sha']:
            raise ValueError('closed loop map hash mismatch')
        cloud=arrays(model)
        np.savez_compressed(out/'cloud.npz',xyz=cloud['center'],color=np.rint(cloud['rgb'].clip(0,1)*255).astype('uint8'),
                            sha=meta['sha'])
    np.savez(out/(a.part+'.npz'),**data,samples=indices)
    movie(out/(a.part+'.mp4'),(image(i) for i in indices),640)
    print(scene,len(indices),len(first),len(now))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=['desk2','room','maps'])
    for key in ['tum','work','old','out']:
        p.add_argument('--'+key,type=Path,required=True)
    setup()
    grab(p.parse_args())
