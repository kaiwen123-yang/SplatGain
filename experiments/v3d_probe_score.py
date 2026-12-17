"""Check only geometry and poses of excluded attempts. No timing enters the comparison."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from experiments.v3b_report import read,save
from experiments.v3c_lens import frame,views


def collect(source,tum,scene):
    root=tum/('rgbd_dataset_freiburg'+scene)
    for row in read(source/scene/'tracking.csv'):
        path=source/scene/row['arm']
        packets,cameras=views(root,path/'track.csv')
        rays=hits=err=good=0
        for i in range(39,len(packets),40):
            if cameras[i] is None:
                continue
            q=frame(root,packets,cameras,i)
            with np.load(path/'z'/f'{i}.npz',allow_pickle=False) as data:
                z=data['depth']
                delta=abs(z-q.depth.astype(float))
                hit=(z>0)&(q.depth>0)
                rays+=int((q.depth>0).sum())
                hits+=int(hit.sum())
                err+=float(delta[hit].sum())
                good+=int((hit&(delta<=.02)).sum())
        yield dict(scene=scene,arm=row['arm'],use='excluded_pair',clients=row['clients'],
                   common=row['common'],issued_ate_cm=row['issued_ate_cm'],final_ate_cm=row['final_ate_cm'],
                   valid=rays,hits=hits,hit_l1_cm=100*err/hits,ok2_pct=100*good/rays,
                   miss_pct=100*(1-hits/rays))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    save(a.out,[r for s in ['1_desk','1_desk2'] for r in collect(a.source,a.tum,s)])
