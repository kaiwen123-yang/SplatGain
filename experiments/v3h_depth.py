"""Depth sensitivity via the same archived five-output v3f CUDA renderer."""
import argparse
import csv
from pathlib import Path
import sys
import os

import numpy as np
from experiments.v3e_measure import FRAMES, read
from experiments.v3e_paired import readouts, support, save
from experiments.v3h_render import numbers


def run(old,arm,path,views,output):
    # The original private runtime has data.py, five_render.py, five.so and K.npy.
    old,path,views,output=[p.resolve() for p in (old,path,views,output)]
    os.chdir(old)
    sys.path.insert(0,str(old))
    from five_render import Renderer
    if arm=='go_shared':
        a=numbers(path)
        raw=tuple(np.array(v,copy=True) for v in (a[:,:3],a[:,55:58],a[:,54],a[:,58:62]))
        model=Renderer(raw,'go')
    else:
        with np.load(path) as z:
            raw=tuple(z[k] for k in ('center','log_scale','opacity_logit','quat'))
        model=Renderer(raw,'sg')
    model.X=np.load(views)
    if np.isfinite(model.X[:,0,0]).sum()!=1270:
        raise ValueError('unequal coverage')
    sums={}
    for n,i in enumerate(FRAMES):
        valid,z,edge=support(read(old/'reference'/f'{i}.depth',(480,640),'<u2'))
        d,_,_=model(i)
        for rule,depth in readouts(d.astype('<f4')).items():
            p=depth[valid]
            hit=p>0
            error=np.abs(p-z)
            correct=hit&(error<=.10)
            values=np.array([len(p),hit.sum(),error[hit].sum(),correct.sum(),(hit&(p-z<-.1)).sum(),
                             (hit&(p-z>.1)).sum(),(hit&(error>1.)).sum(),edge.sum(),(edge&correct).sum()])
            sums[rule]=sums.get(rule,0)+values
        if not n%100:
            print(arm,n,flush=True)
    table=[]
    for key,(valid,hits,abs_m,ok,near,far,severe,edges,ok_edge) in sums.items():
        if valid!=192565612 or hits!=near+far+ok:
            raise ValueError('wrong pixel accounting')
        table.append(dict(arm=arm,rule=key,views=len(FRAMES),valid=int(valid),hits=int(hits),
                          mae_cm=100*abs_m/hits,ok10_pct=100*ok/valid,close_pct=100*near/valid,
                          distant_pct=100*far/valid,miss_pct=100*(1-hits/valid),
                          severe_hit_pct=100*severe/hits,edge10_pct=100*ok_edge/edges))
    save(output,table)
    print(table[0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('old',type=Path)
    p.add_argument('arm',choices=('rich8','original','go_shared'))
    for k in ('path','views','output'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
