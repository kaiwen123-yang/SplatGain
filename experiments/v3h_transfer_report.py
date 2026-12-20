"""Post-seal check and matched support audit for all six private-corridor neural maps."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
from statistics import mean

import numpy as np

from experiments.v3e_measure import FRAMES, read
from experiments.v3e_paired import support,save
from experiments.v3h_score import TRANSFER, chunks
from experiments.v3h_render import decode,digest


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def score_pixels(ref,vis,k):
    valid,z,_=support(read(ref/f'{k}.depth',(480,640),'<u2'))
    labels=('rich8',)+TRANSFER
    stack=np.stack([decode(vis/name,k)[1][valid] for name in labels])
    common=(stack>0).all(0)
    errors=np.abs(stack-z)
    ok=(stack>0)&(errors<=.10)
    return (int(common.sum()),errors[:,common].sum(1),
            (ok&~ok[0]).sum(1),(~ok&ok[0]).sum(1))


def summarize(root,vis,ref,out):
    baseline=json.loads((vis/'rich8'/'rendered.json').read_text())
    schedule=np.load(root/'rich8/D5.npz')['steps']
    checks=[]
    for label in ('rich8',)+TRANSFER:
        model=vis/label
        path=root/label
        meta=json.loads((model/'rendered.json').read_text())
        summary=records(model/'summary.csv')[0]
        if (summary['arm']!=label or int(summary['valid'])!=192565612 or
                any(meta[k]!=baseline[k] for k in ('K','views','queries','missing','gsplat'))
                or digest(path/'D5.npz')!=meta['model'] or not np.array_equal(
                    np.load(path/'D5.npz')['steps'],schedule)):
            raise ValueError('wrong map, readout, or step list')
        log=json.loads((path/'done.json').read_text())
        if label!='rich8':
            events=records(path/'events.csv')
            if ([int(r['index']) for r in events]!=[i for i in range(10204) if i%8 in (0,3,6)]
                    or log['arm']+str(log['seed'])!=label or log['writes']!=3827):
                raise ValueError('wrong event ledger')
            if log['calls']+log['skipped']!=1275 or any(
                    int(r['split'])+int(r['accepted_splits'])>16 for r in events):
                raise ValueError('violated policy')
            for key in ('edited','drop','split','accepted','deferred','withdrawn','stale','skipped'):
                if sum(int(r[key]) for r in events)!=log[key]:
                    raise ValueError('invalid totals')
        keys=('calls','edited','drop','split','deferred','accepted','withdrawn','accepted_splits','stale','skipped','trailing')
        checks.append(dict(method=log.get('arm','base'),seed=log.get('seed',0),points=meta['points'],
                           **{k:log.get(k,0) for k in keys},**{k:float(summary[k]) for k in
                           ('mae_cm','capped_cm','miss_pct','ok2_pct','ok10_pct','severe_hit_pct',
                            'edge10_pct','close_pct','distant_pct','psnr','ssim','lpips')}))
    pixel_count=0
    summed=np.zeros((3,len(checks)))
    for c,errs,fixed,broken in chunks(lambda k:score_pixels(ref,vis,k),4):
        pixel_count+=c
        summed+=np.stack([errs,fixed,broken])
    for idx,r in enumerate(checks):
        err,f,b=summed[:,idx]
        r.update(same_hits=pixel_count,same_mae_cm=100.*err/pixel_count,
                 fixed=int(f),broken=int(b),net_pp=100.*(f-b)/192565612)
        if abs(r['net_pp']-r['ok10_pct']+checks[0]['ok10_pct'])>1e-8:
            raise ValueError('accounting mismatch')
        print(r['method'],r['seed'],r['mae_cm'],r['same_mae_cm'],r['net_pp'])
    save(out,checks)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','vis','ref','out'):
        p.add_argument(k,type=Path)
    summarize(**vars(p.parse_args()))
