"""Audit all physical edits and published anchors. Equal scene/seed weights for terminal outcomes."""
from argparse import ArgumentParser
from pathlib import Path
import json,math
from statistics import mean
import torch
import numpy as np
from experiments.v3k_stream import LABELS,SCENES,SEEDS
from experiments.v3k_panel import CONDITIONS
from experiments.v3h_stream_report import aggregate,publish,read
from experiments.v3h_learn_report import file_sha
from experiments.v3j_learn_stream_report import check_events
from splatgain.seedmap import SeedMap

METHODS=LABELS+[('v3j',s) for s in SEEDS]+[('seed',0)]
METRICS=('mae_cm','ok10_pct','edge2_pct','miss_pct','penalty_cm','psnr','points')


def pairs(detail,arms):
    indexed={(r['arm'],r['scene'],r['seed'],r['readout']):r for r in detail}
    if len(indexed)!=len(detail):raise ValueError('repeated row')
    result=[]
    for arm in arms:
        if arm=='split':continue
        for mode in ['raw','bounded']:
            cases=[]
            for scene in SCENES:
                for seed in SEEDS:
                    a=indexed['split',scene,seed,mode]
                    b=indexed[arm,scene,seed if (arm,seed) in METHODS else 0,mode]
                    if any(a[k]!=b[k] for k in ['track','valid','queries','writes']):
                        raise ValueError('different histories')
                    cases.append([10*(b['mae_cm']-a['mae_cm']),a['ok10_pct']-b['ok10_pct'],
                                  a['psnr']-b['psnr'],b['miss_pct']-a['miss_pct']])
            v=np.array(cases)
            result.append(dict(reference=arm,readout=mode,pairs=len(cases),gain_mm=v[:,0].mean(),
                  without_room_mm=np.delete(v.reshape(4,3,4),SCENES.index('1_room'),axis=0)[:,:,0].mean(),
                  win_depth=int((v[:,0]>0).sum()),ok10_delta=v[:,1].mean(),win_ok10=int((v[:,1]>0).sum()),
                  psnr_delta=v[:,2].mean(),win_psnr=int((v[:,2]>0).sum()),miss_reduction=v[:,3].mean(),
                  all_three=int((v[:,:3]>0).all(1).sum())))
    return result


def terminal(old):
    torch.set_num_threads(1)
    keys={(r['arm'],int(r['seed'])):r['model'] for r in read(Path('output/models.csv'))}
    expected={(r['scene'],r['arm'],int(r['seed']),r['readout']):r
              for r in read(old/'results/v3j/learn/stream_detail.csv')}
    rows=[]
    for scene in SCENES:
        anchor=Path('v3h_maps')/scene/'seed'
        ref=read(anchor/'scores.csv')
        before=read(anchor/'events.csv')
        base,=read(anchor/'sealed.csv')
        if file_sha(Path('tracks')/f'{scene}.csv')!=base['track_sha']:
            raise ValueError('camera digest')
        for arm,seed in METHODS:
            folder=(anchor if arm=='seed' else old/'maps'/scene/f'joint_{seed}' if arm=='v3j'
                     else Path('maps')/scene/f'{arm}_{seed}')
            seal,=read(folder/'sealed.csv')
            if any(base[k]!=seal[k] for k in ['writes','planned','track_sha','scene']):
                raise ValueError('different trajectory')
            model=SeedMap.load(folder/'map.npz')
            if model.fingerprint!=seal['output_sha'] or model.frames!=int(seal['writes']):
                raise ValueError('stale map')
            events=read(folder/'events.csv')
            def total(k):
                return sum(int(r[k]) for r in events) if k in events[0] else 0
            if arm!='seed':
                check_events(events,before,len(model.counts),arm)
                if arm!='v3j':
                    cfg=json.loads((folder/'done.json').read_text())
                    k=arm if arm not in ('site','act','tied') else 'split'
                    if (cfg['model']!=keys.get((k,seed),'') or cfg['policy']!=file_sha(Path('src/splatgain/v3k_learn.py'))
                            or cfg['writer']!=file_sha(Path('experiments/v3k_stream.py')) or cfg['budget']!=64):
                        raise ValueError('wrong policy')
                    if total('changed_vs_direct')!=2*total('replaced_sites')+total('common_swaps'):
                        raise ValueError('inconsistent exchange')
                    if arm=='act' and total('replaced_sites') or arm=='site' and total('common_swaps'):
                        raise ValueError('not isolated')
            scores=read(folder/'scores.csv')
            for mode in ('raw','bounded'):
                group=lambda q:[r for r in q if r['readout']==mode]
                observed=group(scores)
                outcome=aggregate(observed,group(ref))
                outcome['edge10_pct']=100*sum(int(r['edge_ok10']) for r in observed)/sum(int(r['edge_rays']) for r in observed)
                if arm in ('direct','v3j','seed'):
                    prior=expected[scene,'joint' if arm=='v3j' else arm,seed,mode]
                    if any(abs(float(prior[k])-float(outcome[k]))>1.e-7 for k in METRICS[:-1]):
                        raise ValueError('v3j benchmark not reproduced')
                rows.append(dict(scene=scene,arm=arm,seed=seed,readout=mode,writes=seal['writes'],
                     track=seal['track_sha'],output=seal['output_sha'],points=len(model.counts),edits=total('edits'),
                     site_changes=total('replaced_sites'),shared_swaps=total('common_swaps'),
                     revoked=total('restore'),**outcome))
    arms=list(dict.fromkeys(a for a,_ in METHODS))
    macro=[]
    for name in arms:
        for mode in ('raw','bounded'):
            group=[r for r in rows if r['arm']==name and r['readout']==mode]
            macro.append(dict(arm=name,readout=mode,n=len(group),edits=sum(r['edits'] for r in group),
               **{k:mean(r[k] for r in group) for k in METRICS+('edge10_pct',)}))
    comp=pairs(rows,arms)
    for key,table in [('detail',rows),('macro',macro),('pairs',comp)]:
        publish(Path('output'),'stream_'+key,table)
    print('complete',len(rows)//2,sum(r['queries'] for r in rows),flush=True)


def fixed():
    rows=[]
    for scene in ('desk','xyz'):
        for meta in read(Path('frozen')/scene/'manifest.csv'):
            parts=read(Path('panel')/(scene+'_'+meta['index']+'.csv'))
            ref=[r for r in parts if r['arm']=='direct']
            if not ref:raise ValueError('no direct arm')
            keys={int(r['step']):(r['witness'],r['rays']) for r in ref}
            if (len(parts)!=len(keys)*len(CONDITIONS) or {(r['arm'],int(r['seed']),int(r['step']))
                    for r in parts}!={(a,s,h) for a,s in CONDITIONS for h in keys}):
                raise ValueError('missing branches')
            for r in parts:
                if (int(r['edits'])!=64 or keys[int(r['step'])]!=(r['witness'],r['rays'])
                        or int(r['witness'])<=int(r['prefix']) or r['scene']!=scene or r['prefix']!=meta['index']):
                    raise ValueError('unpaired panel')
            rows+=parts
    detail=[]
    for arm,seed in CONDITIONS:
        for scene in ('desk','xyz'):
            for horizon in (1,2,4,8):
                hits=[r for r in rows if r['arm']==arm and int(r['seed'])==seed and int(r['step'])==horizon and r['scene']==scene]
                def total(k):return sum(float(r[k]) for r in hits)
                if not total('hits') or not total('rays'):raise ValueError('empty measurement')
                detail.append(dict(arm=arm,scene=scene,seed=seed,step=horizon,n=len(hits),edits=int(total('edits')),
                    changes=int(total('association_flip')),rays=int(total('rays')),hits=int(total('hits')),
                    mae_mm=1000*total('abs_m')/total('hits'),ok10_pct=100*total('ok10')/total('rays'),
                    gain=total('gain')/total('seen'),psnr=10*math.log10(3*total('rays')/total('sse'))))
    stats=[]
    for arm in dict.fromkeys(m for m,s in CONDITIONS):
        for step in (1,2,4,8):
            group=[r for r in detail if r['arm']==arm and r['step']==step]
            stats.append(dict(arm=arm,step=step,windows=sum(r['n'] for r in group),
                 **{k:mean(r[k] for r in group) for k in ('mae_mm','ok10_pct','gain','psnr')}))
    publish(Path('output'),'panel_detail',detail)
    publish(Path('output'),'panel_macro',stats)
    print('measured',len(rows),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['terminal','fixed'])
    p.add_argument('--old',type=Path,default=Path('../SplatGain-v3j-learn'))
    a=p.parse_args()
    if a.action=='fixed':fixed()
    else:terminal(a.old)
