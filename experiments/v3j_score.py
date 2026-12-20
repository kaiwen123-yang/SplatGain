"""Post-seal metric pass. Scores use the original fold ID, valid depth and colour conventions."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import partial
import csv
import json
import cv2
import numpy as np
from experiments.v3h_render import percept
from experiments.v3h_score import single
from experiments.v3j_protocol import queries
from experiments.v3e_paired import save,color,aggregate


def summary(rows):
    result=aggregate(rows)
    for k in ('common','common_cm','exclusive10_pct'):
        del result[k]
    result.update(color(rows))
    return result


def score(root,ref,arm):
    cv2.setNumThreads(1)
    folder=root/arm
    meta=json.loads((folder/'rendered.json').read_text())
    frames=queries(meta['fold'])
    if meta['arm']!=arm or len(frames)!=meta['queries']:
        raise ValueError('fold mismatch')
    percept(folder,ref,frames=frames)
    lp=json.loads((folder/'lpips.json').read_text())
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for k in range(0,len(frames),16):
            for v,_ in pool.map(partial(single,folder,ref),frames[k:k+16]):
                if v['index']!=frames[len(rows)]:
                    raise ValueError('frame mismatch')
                rows.append(dict(**v,lpips=lp[len(rows)]))
    record=dict(fold=meta['fold'],arm=arm,geometry=meta['points'],colour=meta['extra_points'],
                missing=meta['missing'],**summary(rows))
    for key,data in [('scores',rows),('summary',[record])]:
        tmp=folder/f'{key}.tmp'
        save(tmp,data)
        tmp.replace(folder/f'{key}.csv')
    print(record,flush=True)


def read(folder):
    with (folder/'scores.csv').open() as f:
        return [{k:float(v) if any(t in v for t in ['.','e','E']) else int(v) for k,v in row.items()}
                for row in csv.DictReader(f)]


def collect(home,arms,*,control='evidence'):
    records=[]
    for arm in arms:
        total=[]
        for n in (1,2,3):
            base=home/str(n)/'vis'
            reference=json.loads((base/control/'rendered.json').read_text())
            folder=base/arm
            meta=json.loads((folder/'rendered.json').read_text())
            if any(meta[k]!=reference[k] for k in ('inputs','track','views','K','queries','missing','gsplat','fold')):
                raise ValueError('mismatched cameras')
            rows=read(folder)
            if [r['index'] for r in rows]!=queries(n):
                raise ValueError('missing query')
            total.extend(rows)
            records.append(dict(arm=arm,fold=n,missing=meta['missing'],geometry=meta['points'],
                               colour=meta['extra_points'],**summary(rows)))
        part=records[-3:]
        records.append(dict(arm=arm,fold=0,missing=sum(r['missing'] for r in part),
                       geometry=np.mean([r['geometry'] for r in part]),colour=np.mean([r['colour'] for r in part]),
                       **summary(total)))
    return records


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['score','collect'])
    p.add_argument('folder',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--control',default='evidence')
    a=p.parse_args()
    if a.action=='score':
        for arm in a.arms:
            score(a.folder,a.target,arm)
    else:
        save(a.target,collect(a.folder,a.arms,control=a.control))
