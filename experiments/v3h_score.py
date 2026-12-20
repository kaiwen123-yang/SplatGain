"""Post-seal per-view metrics. Publish aggregates only for the private corridor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np
from experiments.v3e_measure import FRAMES, SECTIONS, read, histogram, quantile
from experiments.v3e_paired import compare, support, aggregate, color, save
from experiments.v3h_render import decode
from splatgain.v3.metrics import ssim

ARMS = ('live','original','rich8','go_shared','go_auto')
TRANSFER = tuple(f'{arm}{seed}' for arm in ('joint','diag') for seed in (11,29,47))


def chunks(fn, workers):
    with ThreadPoolExecutor(workers) as pool:
        for j in range(0,len(FRAMES),2*workers):
            yield from pool.map(fn,FRAMES[j:j+2*workers])


def single(root,ref,k):
    ctx=support(read(ref/f'{k}.depth',(480,640),'<u2'))
    obs=read(ref/str(k),(480,640,3),'u1')
    rgb,z=decode(root,k)
    pair,err=compare(ctx,z,z)
    quality=dict(sse=int(np.square(obs.astype('i4')-rgb).sum(dtype=np.int64)),
                 channels=rgb.size,ssim=ssim(obs.astype('f')/255.,rgb.astype('f')/255.))
    return dict(index=k,**pair['sg'],**quality),histogram(err['sg'])


def metrics(rows,mask,counts,arm,points):
    result=[]
    for label,left,right in SECTIONS+(('shared_cameras',0,10204),):
        part=[r for r in rows if left<=r['index']<right and (label!='shared_cameras' or mask[r['index']])]
        row=aggregate(part)
        row.pop('common')
        row.pop('common_cm')
        row.pop('exclusive10_pct')
        row.update(color(part))
        if label=='all':
            if row['hits']!=int(counts.sum()) or row['valid']!=192565612 or row['views']!=1275:
                raise ValueError('support changed')
            row.update(p50_cm=quantile(counts,50),p95_cm=quantile(counts,95))
        else:
            row.update(p50_cm='',p95_cm='')
        result.append(dict(arm=arm,section=label,gaussians=points,**row))
    if result[-1]['views']!=1270:
        raise ValueError('expected 1270 common cameras')
    return result


def run(root,ref,views,arm,workers,*,additional=()):
    if arm not in ARMS+TRANSFER+additional:
        raise ValueError('unknown arm')
    folder=root/arm
    meta=json.loads((folder/'rendered.json').read_text())
    distances=json.loads((folder/'lpips.json').read_text())
    if (meta['queries']!=1275 or meta['missing']!=(0 if arm=='go_auto' else 5)
            or len(distances)!=1275 or not np.isfinite(distances).all()):
        raise ValueError('incomplete render')
    valid=np.isfinite(np.load(views)[:,0,0])
    cv2.setNumThreads(1)
    rows=[]
    h=0
    for j,(q,counts) in enumerate(chunks(partial(single,folder,ref),workers)):
        if q['index']!=FRAMES[j]:
            raise ValueError('wrong frame order')
        h=h+counts
        rows.append(dict(**q,lpips=distances[j]))
    table=metrics(rows,valid,h,arm,meta['points'])
    for file,data in [('scores.csv',rows),('summary.csv',table)]:
        dst=folder/file
        tmp=dst.with_suffix('.tmp')
        save(tmp,data)
        tmp.replace(dst)
    print(arm,table[0],flush=True)


def common(root,ref,k):
    v,z,_=support(read(ref/f'{k}.depth',(480,640),'<u2'))
    pred=np.stack([decode(root/arm,k)[1][v] for arm in ARMS])
    common=(pred>0).all(0)
    r=np.abs(pred-z)
    def ok(a):
        return (pred[a]>0)&(r[a]<=.10)
    improved=ok(2)&~ok(1)
    damaged=~ok(2)&ok(1)
    return dict(index=k,valid=int(len(z)),n=int(common.sum()),
                fixed=int(improved.sum()),broken=int(damaged.sum()),
                **{a:float(r[j,common].sum()) for j,a in enumerate(ARMS)})


def finish(root,ref,out,workers):
    table=[]
    for arm in ARMS:
        with (root/arm/'summary.csv').open() as f:
            table.extend(csv.DictReader(f))
    rows=list(chunks(partial(common,root,ref),workers))
    if tuple(x['index'] for x in rows)!=FRAMES:
        raise ValueError('incomplete evaluation')
    for r in table:
        if r['section']=='shared_cameras':
            n=rows
        else:
            lo,hi=next((lo,hi) for label,lo,hi in SECTIONS if r['section']==label)
            n=[v for v in rows if lo<=v['index']<hi]
        count=sum(v['n'] for v in n)
        r['same_hit_pixels']=count
        r['same_hit_mae_cm']=100*sum(v[r['arm']] for v in n)/count
    scores=[]
    for label,lo,hi in SECTIONS:
        part=[v for v in rows if lo<=v['index']<hi]
        row=dict(section=label,**{k:sum(v[k] for v in part) for k in ('valid','fixed','broken')})
        row['net_pp']=100*(row['fixed']-row['broken'])/row['valid']
        values={r['arm']:float(r['ok10_pct']) for r in table if r['section']==label}
        if abs(values['rich8']-values['original']-row['net_pp'])>1e-9:
            raise ValueError('unbalanced repair ledger')
        scores.append(row)
    out.mkdir(exist_ok=True,parents=True)
    save(out/'maps.csv',table)
    save(out/'repairs.csv',scores)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=ARMS+TRANSFER+('finish',))
    p.add_argument('root',type=Path)
    p.add_argument('ref',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    if a.arm=='finish':
        finish(a.root,a.ref,a.target,a.workers)
    else:
        run(a.root,a.ref,a.target,a.arm,a.workers)
