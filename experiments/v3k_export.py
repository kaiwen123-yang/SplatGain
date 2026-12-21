"""Private lossless GOFusion inputs, one copy of each allowed RGB-D image and separate manifests."""
from argparse import ArgumentParser
import csv,json,os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import verify,poses,keep,LAPS,read,lap


def export(manifest,frames,out):
    import lz4.frame
    cv2.setNumThreads(1)
    if (frames/'sealed').read_text().strip()!=sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('wrong input version')
    for kind in ('rgb0','depth0'):
        (out/'blobs'/kind).mkdir(exist_ok=True,parents=True)
    records=[r for r in read(manifest) if int(r['map']) and lap(int(r['id']))]
    if [int(r['id']) for r in records]!=sorted(set().union(*(keep(i) for i in LAPS))):
        raise ValueError('frame split')
    def write(r):
        k=int(r['id'])
        data=lz4.frame.decompress((frames/str(k)).read_bytes())
        res=[]
        for tag,a in [('rgb0',np.frombuffer(data,'u1',count=921600).reshape(480,640,3)[:,:,::-1]),
                      ('depth0',np.frombuffer(data,'<u2',offset=921600).reshape(480,640))]:
            f=out/'blobs'/tag/f'm{k:05d}.png'
            if not cv2.imwrite(str(f),a,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError(f)
            res.append(cv2.imread(str(f),-1))
        if sha256(res[0][:,:,::-1].tobytes()+res[1].tobytes()).hexdigest()!=r['sha']:
            raise ValueError('lossy export')
    with ThreadPoolExecutor(4) as pool:
        for j,_ in enumerate(pool.map(write,records)):
            if j%500==0:print(j,flush=True)


def fold(root,out,folds=LAPS):
    for n in folds:
        src=root/str(n)
        info,rows=verify(src)
        cams=poses(src/'track.npz',keep(n))
        mav=out/str(n)/'mav0'
        mav.mkdir(exist_ok=True,parents=True)
        (mav.parent/'sealed.json').write_text(json.dumps(info))
        with (mav/'gt_trajectory.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('timestamp px py pz qx qy qz qw'.split())
            w.writerows([r['t'],*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat()]
                        for r,T in zip(rows,cams,strict=True))
        for kind in ('rgb0','depth0','cam0','cam1'):
            folder=mav/kind
            folder.mkdir(exist_ok=True)
            with (folder/'data.csv').open('w',newline='') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow(['#timestamp [ns]','filename'])
                for r in rows:
                    w.writerow([r['t'],f"m{int(r['id']):05d}.png"])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['sensors','poses'])
    p.add_argument('paths',nargs='+',type=Path)
    a=p.parse_args()
    (export if a.action=='sensors' else fold)(*a.paths)
    d=a.paths[-1]
    files=sorted(d.glob('blobs/*/*.png') if a.action=='sensors' else d.glob('[123]/**/*.csv'))
    if len(files)!=(6948 if a.action=='sensors' else 15):raise ValueError('wrong export set')
    with (d/(a.action+'.sha')).open('w') as f:
        for path in files:
            f.write(sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(d))+'\n')
