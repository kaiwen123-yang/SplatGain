"""v3h common-input GOFusion replay and post-seal checks, 640 by 480 RGB-D."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3h_inputs import writes


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def select(manifest, trajectory):
    ids=writes(manifest)
    stamps={int(r['id']):int(r['t']) for r in manifest}
    with np.load(trajectory,allow_pickle=False) as d:
        if (len(d['ids'])!=8923 or not set(d['ids'])<=set(stamps)
                or not (np.diff(d['ids'])>0).all()):
            raise ValueError('invalid trajectory')
        poses=dict(zip(d['ids'],d['poses']))
    return [(i,stamps[i],poses[i]) for i in ids]


def export(root, cache, manifest, trajectory, *, selected=None):
    import lz4.frame
    cv2.setNumThreads(1)
    rows=read(manifest)
    stream=select(rows,trajectory) if selected is None else selected
    digest={int(r['id']):r['sha'] for r in rows}
    if (cache/'sealed').read_text().strip()!=sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('unverified stream')
    mav=root/'mav0'
    for typ in ('rgb0','depth0','cam0','cam1'):
        folder=mav/typ
        folder.mkdir(parents=True,exist_ok=True)
        if typ.startswith('cam'):
            if not (folder/'data').is_symlink():
                (folder/'data').symlink_to('../rgb0/data',target_is_directory=True)
        else:
            (folder/'data').mkdir(exist_ok=True)
        with (folder/'data.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['#timestamp [ns]','filename'])
            w.writerows((t,f'm{i:05}.png') for i,t,_ in stream)
    def save(i):
        b=lz4.frame.decompress((cache/str(i)).read_bytes())
        rgb=np.frombuffer(b,'u1',count=640*480*3).reshape(480,640,3)
        z=np.frombuffer(b,'<u2',offset=640*480*3).reshape(480,640)
        result=[]
        for name,im in [('rgb0',rgb[:,:,::-1]),('depth0',z)]:
            path=mav/name/'data'/f'm{i:05}.png'
            if not cv2.imwrite(str(path),im,[cv2.IMWRITE_PNG_COMPRESSION,1]):
                raise OSError(path)
            result.append(cv2.imread(str(path),-1))
        if sha256(result[0][:,:,::-1].tobytes()+result[1].tobytes()).hexdigest()!=digest[i]:
            raise ValueError('decoding changed')
    with ThreadPoolExecutor(4) as pool:
        for n,_ in enumerate(pool.map(save,[i for i,_,_ in stream])):
            if not n%500:
                print('verified',n,flush=True)
    # The name is required by the given-pose interface. These are estimates.
    with (mav/'gt_trajectory.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('timestamp px py pz qx qy qz qw'.split())
        w.writerows([t,*p[:3,3],*Rotation.from_matrix(p[:3,:3]).as_quat()] for i,t,p in stream)
    (root/'prepared').write_text(sha256(trajectory.read_bytes()).hexdigest())


def check(root,manifest,trajectory, *, selected=None):
    stream=select(read(manifest),trajectory) if selected is None else selected
    if (root/'prepared').read_text().strip()!=sha256(trajectory.read_bytes()).hexdigest():
        raise ValueError('trajectory changed')
    poses=read(root/'mav0/gt_trajectory.csv')
    for (_,t,T),r in zip(stream,poses,strict=True):
        p=[float(r['p'+k]) for k in 'xyz']
        R=Rotation.from_quat([float(r['q'+k]) for k in 'xyzw']).as_matrix()
        if int(r['timestamp'])!=t or not np.allclose(T[:3,:3],R,rtol=0,atol=1e-8) or not np.array_equal(T[:3,3],p):
            raise ValueError('pose mismatch')
    run=root/'goRun'
    log=(run/'run.log').read_text(errors='replace')
    used=[(int(t),int(u)) for t,u in re.findall('SG8 RETURN ([0-9]+) ([0-9]+)',log)]
    if used!=[(t,t) for i,t,p in stream] or 'GS integration failed' in log:
        raise ValueError('incomplete integration ledger')
    wall=json.loads((run/'wall.json').read_text())
    if wall['return_code']!=0:
        raise ValueError('program error')
    row,=read(next(run.glob('*run_summary.csv')))
    model=run/f'gs/merged/iteration_{len(stream)}/point_cloud.ply'
    if not model.is_file():
        raise ValueError('missing GOFusion output')
    summary=dict(writes=len(used),keyframes=int(row['keyframes']),
                 points=int(row['final_global_gaussian_count']),app=wall['app_sha256'],
                 sha=sha256(model.read_bytes()).hexdigest())
    print(summary)
    (root/'done.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['export','check'])
    for k in ('root','manifest','trajectory'):
        p.add_argument(k,type=Path)
    p.add_argument('--cache',type=Path)
    a=p.parse_args()
    if a.action=='export':
        export(a.root,a.cache,a.manifest,a.trajectory)
    else:
        check(a.root,a.manifest,a.trajectory)
