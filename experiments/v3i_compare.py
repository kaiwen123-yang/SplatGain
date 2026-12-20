"""Full-support readouts and repair counts for sealed v3i maps with common cameras."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import json
from functools import partial

import numpy as np
from experiments.v3e_measure import FRAMES, read
from experiments.v3e_paired import support,save
from experiments.v3h_render import decode
from experiments.v3h_score import chunks


def compare_one(ref,vis,arms,k):
    valid,z,_=support(read(ref/f'{k}.depth',(480,640),'<u2'))
    values=np.stack([decode(vis/arm,k)[1][valid] for arm in arms])
    hit=values>0
    err=np.abs(values-z)
    within=(err<=.1)&hit
    rows=[]
    for j in range(len(arms)):
        row=[]
        for idx in (0,1):
            common=hit[j]&hit[idx]
            row.extend([int(common.sum()),err[j,common].sum(),err[idx,common].sum(),
                        int((within[j]&~within[idx]).sum()),int((~within[j]&within[idx]).sum())])
        rows.append(row)
    return np.array(rows)


def evaluate(ref,vis,out,arms,workers):
    if len(arms)<3 or arms[:2]!=['rich8','go_shared'] or len(set(arms))!=len(arms):
        raise ValueError('need the frozen v3h and GOFusion first')
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    reference=None
    for label in arms:
        meta=json.loads((vis/label/'rendered.json').read_text())
        if reference is None:
            reference=meta
        if any(meta[k]!=reference[k] for k in ('K','views','gsplat','queries','missing')):
            raise ValueError('readout mismatch')
        with (vis/label/'summary.csv').open() as f:
            table=list(csv.DictReader(f))
        if (table[0]['arm']!=label or int(table[0]['valid'])!=192565612 or int(table[0]['views'])!=1275
                or int(table[-1]['views'])!=1270 or int(table[0]['gaussians'])!=meta['points']):
            raise ValueError('wrong query or map')
        rows+=table
    totals=sum(chunks(partial(compare_one,ref,vis,arms),workers))
    global_data={r['arm']:r for r in rows if r['section']=='all'}
    comparisons=[]
    for j,arm in enumerate(arms):
        for i in (0,1):
            refarm=arms[i]
            n,sse,base,fixed,broken=totals[j,5*i:5*i+5]
            delta=(fixed-broken)*100./192565612
            if abs(float(global_data[arm]['ok10_pct'])-float(global_data[refarm]['ok10_pct'])-delta)>1e-8:
                raise ValueError('disagreeing corrected rays')
            comparisons.append(dict(arm=arm,reference=refarm,common=int(n),common_cm=sse*100/n,
                baseline_common_cm=base*100/n,fixed=int(fixed),broken=int(broken),net_pp=delta))
    save(out/'maps.csv',rows)
    save(out/'paired.csv',comparisons)
    print('verified',len(arms),len(FRAMES),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('ref','vis','out'):
        p.add_argument(name,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--workers',type=int,default=4)
    evaluate(**vars(p.parse_args()))
