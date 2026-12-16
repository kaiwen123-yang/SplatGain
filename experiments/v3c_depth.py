"""Sensitivity: normalized depth moment on exactly the original hit support."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from experiments.v3b_report import save
from experiments.v3c_lens import views,frame,read_ply,to_field,Tiled,file_hash
from experiments.v3_map_projection import bounded_field
from experiments.v3c_score import QUERY,ORDER
from splatgain.v3.metrics import image_scores,pool
from splatgain.seedmap import SeedMap


def mean_depth(img):
    good=img[...,5]>0
    z=np.zeros_like(img[...,3])
    if not np.all(img[...,4][good]>=.5-1.e-8):
        raise ValueError('incomplete opacity on hit support')
    z[good]=img[...,3][good]/img[...,4][good]
    return z


def run(a):
    packets,poses=views(a.root)
    refs={i:frame(a.root,packets,poses,i) for i in QUERY}
    totals=[]
    engine=Tiled('cuda')
    for j,name in enumerate(ORDER):
        path=a.runs/f'{j:02}_{name}'
        cfg=json.loads((path/'done.json').read_text())
        if name=='go':
            f,=(path/'output/gs/merged').glob('iteration_*/point_cloud.ply')
            field=to_field(read_ply(f))
        else:
            f=path/'output/map.npz'
            field={k:v.numpy() for k,v in vars(SeedMap.load(f).field).items()}
        if file_hash(f)!=cfg['map_sha']:
            raise ValueError('map changed')
        rgb=np.load(path/'readout/rgb.npy',mmap_mode='r',allow_pickle=False)
        rows=[]
        for i,q in refs.items():
            im=engine(bounded_field(field,q.K,q.pose,q.size),q.K,q.pose,q.size)[0]
            np.testing.assert_array_equal(im[...,5],np.load(path/f'readout/{i}_bounded.npy'))
            z=mean_depth(im)
            rows.append(dict(status='ok',points=cfg['points'],**image_scores(z,rgb[i]/255.,q)))
        result=pool(rows)
        totals.append(dict(trial=j,method=name,hits=result['hits'],rays=result['rays'],
                           **{k:result[k] for k in ['hit_l1_cm','ok2_pct','near_pct','far_pct','miss_pct']}))
        print(j,name,result['hit_l1_cm'],flush=True)
    save(a.out,totals)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','runs','out'):
        p.add_argument('--'+k,required=True,type=Path)
    run(p.parse_args())
