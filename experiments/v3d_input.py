"""Make physically separated sensor manifests. This module never opens a pose file."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import csv
import json
import os

import cv2
import numpy as np
from splatgain.v3.tum import K,pairs,role
from experiments.s0_external import configure
from experiments.v3_external import Grid
from experiments.s8_trace_build import APP
from experiments.v3d_rectify import dense_right

BASELINE=.075


def isolate(root,folder):
    seq,_=pairs(root)
    folder.mkdir(parents=True,exist_ok=False)
    digest=sha256()
    for k in ['rgb','depth']:
        (folder/k).mkdir()
    with (folder/'sensor.jsonl').open('x') as out:
        for i,(t,d,line) in enumerate(seq):
            if role(i,40)!='sensor':
                continue
            r=json.loads(line)
            r['depth_time']=d
            for k in ('rgb','depth'):
                src=(root/r[k]).resolve(strict=True)
                r[k]=f'{k}/{i:05}.png'
                (folder/r[k]).symlink_to(src)
                digest.update(src.read_bytes())
            text=json.dumps(r,sort_keys=True)
            digest.update(text.encode())
            out.write(text+'\n')
    return digest.hexdigest()


def records(folder):
    with (folder/'sensor.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if set(r)!={'id','timestamp','depth_time','rgb','depth','K','depth_scale'} or int(r['id'])%40==39:
                raise ValueError('sensor-only records required')
            yield r


def virtual_right(gray,z,baseline=BASELINE):
    """Rectified virtual view, same-instant sensor depth, foreground wins.

    Each row is warped independently. For a collision the last source x is
    closest to the camera. Invalid depth and disocclusion are left blank.
    """
    h,w=z.shape
    x=np.arange(w,dtype=np.float32)[None,:]
    disparity=K[0,0]*baseline*5000./np.maximum(z,1).astype(np.float32)
    target=np.rint(x-disparity).astype(np.int32)
    y,sx=np.nonzero((target>=0)&(target<w)&(z>0))
    pix=y*w+target[y,sx]
    lut=np.full(h*w,-1,np.int32)
    np.maximum.at(lut,pix,sx.astype(np.int32))
    lut=lut.reshape(h,w)
    return np.where(lut<0,0,gray[np.arange(h)[:,None],lut]).astype(np.uint8)


def prepare(folder,out,install,kind):
    if kind not in ('copy','sparse','stereo'):
        raise ValueError('unregistered adapter')
    cfg=out/'config'
    mav=out/'mav0'
    configure(install/'src/GOFusion/config/tum_rgbd',cfg,Grid,'dn',True)
    se=cfg/'se2.yaml'
    text=se.read_text()
    for old,new in [('depth_scaling_factor: 0.001','depth_scaling_factor: 0.0002'),
                    ('near_plane: 0.12','near_plane: 0.4'),('far_plane: 8.0','far_plane: 10'),
                    ('gs_save_fisher: true','gs_save_fisher: false'),('write_mesh_output: true','write_mesh_output: false'),
                    ('gs_show_preview: true','gs_show_preview: false')]:
        if text.count(old)!=1:
            raise ValueError(old)
        text=text.replace(old,new)
    se.write_text(text)
    ok=cfg/'okvis2.yaml'
    text=ok.read_text().replace('save_rendered_rgb: true','save_rendered_rgb: false')
    if kind!='copy':
        # Only camera 1 moves, parallel to the optical plane. The actual mapping camera is unchanged.
        parts=text.split('- {T_SC:')
        if len(parts)!=4 or '1.0000, 0.0000, 0.0000, 0.0000,' not in parts[2]:
            raise ValueError('unknown rig')
        parts[2]=parts[2].replace('1.0000, 0.0000, 0.0000, 0.0000,',f'1.0000, 0.0000, 0.0000, {BASELINE},',1)
        text='- {T_SC:'.join(parts)
    ok.write_text(text)
    for k in ('cam0','cam1','depth0','rgb0'):
        (mav/k/'data').mkdir(parents=True)
    tracking,mapping=[],[]
    for r in records(folder):
        i=int(r['id'])
        name=f'{i:05}.png'
        stamp=round(r['timestamp']*1e9)
        tracking.append((stamp,name))
        rgb=folder/r['rgb']
        depth=folder/r['depth']
        (mav/'cam0/data'/name).symlink_to(rgb)
        right=mav/'cam1/data'/name
        if kind=='copy':
            right.symlink_to(rgb)
        else:
            project=dense_right if kind=='stereo' else virtual_right
            img=project(cv2.imread(str(rgb),0),cv2.imread(str(depth),-1),BASELINE)
            if not cv2.imwrite(str(right),img,[cv2.IMWRITE_PNG_COMPRESSION,1]):
                raise IOError('virtual image')
        if i%8==0:
            mapping.append((stamp,name))
            for k,path in [('depth0',depth),('rgb0',rgb)]:
                (mav/k/'data'/name).symlink_to(path)
    for k,rows in [('cam0',tracking),('cam1',tracking),('depth0',mapping),('rgb0',mapping)]:
        with (mav/k/'data.csv').open('x') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['#timestamp [ns]','filename'])
            writer.writerows(rows)
    if (mav/'gt_trajectory.csv').exists():
        raise ValueError('pose injection')
    return [str(install/'equal'/APP),'--headless',str(ok),str(se),str(mav),str(out)]


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['isolate','copy','sparse','stereo'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    folder=a.out.resolve()
    if a.mode=='isolate':
        print(isolate(a.root,folder))
    else:
        from time import perf_counter
        t=perf_counter()
        args=prepare(a.root.resolve(),folder,Path(os.environ['GO']),a.mode)
        print('frontend preparation',perf_counter()-t,'adapter',a.mode,'baseline',BASELINE,flush=True)
        os.environ['LD_LIBRARY_PATH']=os.environ['L']
        os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',GLOG_logtostderr='1',OPENCV_LOG_LEVEL='ERROR')
        os.execv(args[0],args)
