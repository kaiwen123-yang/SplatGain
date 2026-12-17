"""Run the registered D0 + D5_k32 mapper on a sealed common pose export."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import csv
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v3_map_fit import prepare,setup,Keyframes,schedule,snapshot,SeedMap
from experiments.v3_map_seed import low
from splatgain.real.sequence import Frame
from splatgain.v3.tum import K


def frames(root):
    def rows(name):
        with (root/name).open() as f:
            return list(csv.reader(f))[1:]
    manifest=root/'indices.json'
    ids=json.loads(manifest.read_text()) if manifest.is_file() else list(range(0,573,8))
    if not ids or ids!=sorted(set(ids)) or ids[0]!=0 or any(i%8 for i in ids):
        raise ValueError('invalid sensor schedule')
    for j,(im,depth,cam,index) in enumerate(zip(rows('rgb0/data.csv'),rows('depth0/data.csv'),
                                           rows('gt_trajectory.csv'),ids,strict=True)):
        if im!=depth or im[0]!=cam[0] or im[1]!=f'm{j:05}.png':
            raise ValueError('unpaired frame')
        v=np.asarray(cam[1:],float)
        T=np.eye(4)
        T[:3,:3],T[:3,3]=Rotation.from_quat(v[3:7]).as_matrix(),v[:3]
        rgb=cv2.imread(str(root/'rgb0/data'/im[1]),cv2.IMREAD_COLOR)
        z=cv2.imread(str(root/'depth0/data'/depth[1]),cv2.IMREAD_UNCHANGED)
        if rgb.shape!=(480,640,3) or z.dtype!=np.uint16 or z.shape!=(480,640):
            raise ValueError('unexpected sensor grid')
        yield Frame(str(index),int(cam[0])*1e-9,K.copy(),T,
                    cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB).astype('f')/255.,z.astype('f')/5000.)


def run(a):
    setup()
    start=perf_counter()
    model=SeedMap(max_additions=3072)
    views=[]
    for f in frames(a.input):
        model.update(low(f,f.pose))
        views.append(f)
    if not views:
        raise ValueError('no mapping frames')
    fused=perf_counter()
    window=Keyframes.from_frames(views)
    opt,counts,_,_=prepare(model,window,5)
    batches=schedule(views,32)
    for j in batches:
        loss=opt.step(window.sample(j))
        if not torch.isfinite(loss):
            raise ValueError('invalid training loss')
    result=snapshot(model,opt.p,counts)
    torch.cuda.synchronize()
    opt_end=perf_counter()
    result.save(a.output/'map.npz')
    report=dict(integrated=len(views),points=len(result.counts),steps=len(batches),
                seen=len(set(i for q in batches for i in q)),fusion_s=fused-start,
                refine_s=opt_end-fused,internal_s=perf_counter()-start)
    (a.output/'map.json').write_text(json.dumps(report))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ['input','output']:
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
