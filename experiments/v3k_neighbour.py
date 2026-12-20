"""Exploratory. Predict returns including displaced loss on nearby, untouched stencils."""
from pathlib import Path
from argparse import ArgumentParser
from statistics import mean
import os,json
import numpy as np
import torch
import cv2
from experiments.v3k_train import train,SEEDS,TRAIN,stack_rows
from experiments.v3k_forks import load
from experiments.v3k_stream import run,SCENES
from experiments.v3h_stream_report import aggregate,publish,read
from experiments.v3h_learn_report import file_sha
from experiments.v3j_learn_stream_report import check_events
from splatgain.v3k_learn import labels
from splatgain.seedmap import SeedMap

ARMS=('split','mlp')


def share(f,sites):
    # Rows are affected rays, columns are causes. No recursively propagated credit.
    eligible=torch.zeros(len(f),dtype=torch.bool)
    eligible[sites]=True
    links=f*eligible[None,:]
    mass=links.sum(1,keepdim=True)
    links=links/mass.clamp_min(.05)
    return (~eligible[:,None])*links


def spillover(record):
    W=share(record['features']['affinity'],record['sites'])
    before=record['base'][None]-record['cost']
    visible=record['seen'][None]
    effect=(before*visible)@W
    # Keep supervised rows limited to the same observed candidates as the original run.
    targets,valid=labels(dict(record,cost=record['cost']-effect),'split')
    if not torch.isfinite(targets).all():raise ValueError('invalid target')
    return targets,valid,float((effect*visible).abs().sum())


def batch(root):
    items=[]
    stats=[]
    for scene in TRAIN:
        for row in read(root/'cache'/scene/'checked.csv'):
            z=load(root/'forks'/scene/(row['index']+'.pt'))
            if z['scene']!=scene or z['source']!=row['track_sha'] or z['uid']!=row['ids_sha']:
                raise ValueError('source mismatch')
            y,valid,magnitude=spillover(z)
            items.append(dict(f=z['features'],y=y,valid=valid))
            stats.append(magnitude)
    assert len(stats)==288 and sum(stats)>0
    return stack_rows(items),stats


def summarize(root):
    details=[]
    for arm in ARMS:
        for seed in SEEDS:
            key=f'{arm}_{seed}'
            checksum=file_sha(Path('fit')/key/'model.pt')
            for scene in SCENES:
                folder=Path('maps')/scene/key
                reference=root/'v3h_maps'/scene/'seed'
                meta,=read(folder/'sealed.csv')
                cfg=json.loads((folder/'done.json').read_text())
                if (file_sha(Path('tracks')/(scene+'.csv'))!=meta['track_sha'] or
                    cfg['model']!=checksum or cfg['seed']!=seed or cfg['arm']!=arm or
                    SeedMap.load(folder/'map.npz').fingerprint!=meta['output_sha']):
                    raise ValueError('different run')
                events=read(folder/'events.csv')
                check_events(events,read(reference/'events.csv'),int(meta['points']),arm)
                for m in ('raw','bounded'):
                    group=lambda d:[r for r in read(d/'scores.csv') if r['readout']==m]
                    score=aggregate(group(folder),group(reference))
                    details.append(dict(arm=arm,seed=seed,scene=scene,readout=m,model=checksum,
                        output=meta['output_sha'],edits=sum(int(r['edits']) for r in events),**score))
    controls=read(root/'output/stream_detail.csv')
    averages=[]
    for arm in ARMS:
        for mode in ('raw','bounded'):
            rows=[r for r in details if r['arm']==arm and r['readout']==mode]
            def delta(target,key):
                s=[]
                for r in rows:
                    ref,=[v for v in controls if v['arm']==target and v['readout']==mode and
                        v['scene']==r['scene'] and int(v['seed'])==(0 if target=='direct' else r['seed'])]
                    assert int(ref['edits'])==r['edits'] and int(ref['valid'])==r['valid']
                    s.append(float(ref[key])-r[key])
                return np.array(s)
            z=delta('direct','mae_cm')*10
            averages.append(dict(arm=arm,readout=mode,matched=12,vs_direct_mm=z.mean(),
                wins=int((z>0).sum()),without_room_mm=mean(float(d) for d,r in zip(z,rows) if r['scene']!='1_room'),
                vs_base_mm=10*delta(arm,'mae_cm').mean(),**{k:mean(r[k] for r in rows)
                  for k in ('mae_cm','ok10_pct','edge2_pct','miss_pct','psnr')}))
    publish(root/'output','neighbour_detail',details)
    publish(root/'output','neighbour_macro',averages)
    print(len(details),sum(r['queries'] for r in details),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('command')
    a=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root=Path.cwd()
    os.chdir(root/'external')
    if a.command=='summary':summarize(root)
    else:
        arm,seed=a.command.split('_')
        seed=int(seed)
        assert arm in ARMS and seed in SEEDS
        torch.cuda.set_per_process_memory_fraction(.06)
        with torch.cuda.stream(torch.cuda.Stream()):
            data,stats=batch(root)
            train(arm,seed,data)
        del data
        torch.cuda.empty_cache()
        for scene in SCENES:run(scene,arm,seed)
