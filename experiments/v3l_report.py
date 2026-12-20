"""Check paired receipts first, then average seeds within scene and scenes within split."""
from pathlib import Path
import json,os,sys
from statistics import mean
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3l_external import SCENES
from experiments.v3l_exchange import EXCHANGES
from experiments.v3l_stream import LABELS,SEEDS
from splatgain.v3_learn_data import TRAIN,DEV

OUT=Path('results/v3l')
FIELDS=('points','mae_cm','capped_cm','ok10_pct','edge10_pct','miss_pct','psnr','ssim','lpips')
COUNT=('planned','views','missing','valid','writes')


def averages(rows,fields=FIELDS):
    if not rows:raise ValueError('empty group')
    return {k:mean(float(r[k]) for r in rows) for k in fields}


def report(exchange):
    root=Path(os.environ['DATA'])
    labels=[('go',0),*LABELS]
    if exchange:labels+=[(a,k) for a in EXCHANGES for k in SEEDS]
    rows=[]
    checks=[]
    paired=[]
    checks_delta=[]
    models={(r['arm'],int(r['seed'])):r['model'] for q in [Path('results/v3k/learn'),OUT]
            for r in read(q/'models.csv')}
    for scene in SCENES:
        ids=None
        fixed=None
        for arm,k in labels:
            path=root/'scores'/scene/f'{arm}_{k}'
            r,=read(path/'summary.csv')
            views=read(path/'per_view.csv')
            index=[(int(v['index']),int(v['valid'])) for v in views]
            record=[r[q] for q in ('track','queries','gsplat',*COUNT)]
            if fixed is None:fixed,ids=record,index
            if (fixed!=record or index!=ids or r['arm']!=arm or r['scene']!=scene or int(r['seed'])!=k
                    or len(views)!=int(r['views']) or len(views)+int(r['missing'])!=int(r['planned'])
                    or any(i%40!=39 for i,_ in index)):
                raise ValueError('unpaired query')
            stats=dict(windows=0,edits=0,replaced_sites=0,common_swaps=0)
            if arm!='go':
                folder=root/'maps'/scene/f'{arm}_{k}'
                event=read(folder/'events.csv')
                seal,=read(folder/'sealed.csv')
                conf=json.loads((folder/'done.json').read_text())
                changes=[a for a in event if int(a['edits'])]
                if (conf['model']!=('' if arm=='direct' else models[arm.split('_')[0],k])
                        or seal['output_sha']!=r['map_sha'] or seal['points']!=r['points']
                        or sum(int(q['integrated']) for q in event)!=int(r['writes'])
                        or len(changes)+1!=int(r['writes']) or any((int(q['sites']),int(q['edits']))!=(204,64)
                                                                    for q in changes)):
                    raise ValueError('edit mismatch')
                stats.update(windows=len(changes),**{j:sum(int(q[j]) for q in changes)
                                          for j in ('edits','replaced_sites','common_swaps')})
                if (arm.endswith('_site') and stats['common_swaps']) or (arm.endswith('_act') and stats['replaced_sites']):
                    raise ValueError('exchange failed')
                if arm.endswith('_guard') and any(max(int(v[q]) for q in ('replaced_sites','common_swaps'))>8 for v in changes):
                    raise ValueError('guard failed')
                checks.append(dict(scene=scene,arm=arm,seed=k,writer=conf['writer'],events=digest(folder/'events.csv'),
                                   table=digest(path/'per_view.csv')))
            rows.append(dict(scene=scene,arm=arm,seed=k,**{j:r[j] for j in (*COUNT,*FIELDS,'map_sha','queries')},**stats))
    arms=list(dict.fromkeys(r['arm'] for r in rows))
    for s in SCENES:
        for a in arms:
            part=[r for r in rows if r['scene']==s and r['arm']==a]
            if len(part)!=(1 if a in ('go','direct') else 3):raise ValueError('incomplete seeds')
            paired.append(dict(scene=s,arm=a,seeds=len(part),**{k:int(part[0][k]) for k in COUNT},**averages(part)))
    macro=[]
    for split,scenes in [('dev',DEV),('train',TRAIN)]:
        for a in arms:
            group=[r for r in paired if r['arm']==a and r['scene'] in scenes]
            macro.append(dict(split=split,arm=a,scenes=len(group),seeds=group[0]['seeds'],
                         **{k:sum(r[k] for r in group) for k in COUNT},**averages(group)))
        for base in [q for q in arms if q!='trace']:
            for key in FIELDS[1:]:
                sign=1 if key in ('ok10_pct','edge10_pct','psnr','ssim') else -1
                def diffs(s):
                    part=[v for v in rows if v['scene']==s]
                    def value(a,k):
                        r,=[r for r in part if r['arm']==a and r['seed'] in (0,k)]
                        return float(r[key])
                    return [sign*(value('trace',k)-value(base,k)) for k in SEEDS]
                delta=np.array([diffs(s) for s in scenes])
                check=dict(split=split,control=base,metric=key,improvement=float(delta.mean()),
                           seeds_won=int((delta.mean(0)>0).sum()),scenes_won=int((delta.mean(1)>0).sum()),
                           cells_won=int((delta>0).sum()),cells=int(delta.size))
                checks_delta.append(check)
    for name,items in [('tum',rows),('by_scene',paired),('macro',macro),('paired',checks_delta),('seals',checks)]:
        publish(OUT,('all_' if exchange else '')+name,items)
    for r in macro:
        print(r['split'],r['arm'],*[round(r[k],5) for k in ('mae_cm','capped_cm','ok10_pct','psnr')],flush=True)


def horizon():
    root=Path(os.environ['DATA'])/'output'
    items=[]
    for scene in SCENES:
        data=read(root/f'horizon_{scene}.csv')
        if len(data)!=600:raise ValueError('incomplete horizon')
        baseline={}
        for v in data:
            key=(v['window'],v['h'])
            current=(v['elapsed'],v['pixels'])
            if baseline.setdefault(key,current)!=current or v['edits']!='64':raise ValueError('unequal stencils')
        for arm,seed in sorted(set((q['arm'],q['seed']) for q in data)):
            for h in [1,2,4,8,16]:
                records=[q for q in data if (q['arm'],q['seed'],int(q['h']))==(arm,seed,h)]
                if len({r['window'] for r in records})!=12:raise ValueError('missing prefix')
                def total(k):return sum(float(q[k]) for q in records)
                items.append(dict(scene=scene,arm=arm,seed=seed,h=h,windows=len(records),valid=int(total('pixels')),
                              hit=int(total('hit')),mae_cm=100*total('abs_m')/total('hit'),
                              ok10_pct=100*total('ok10')/total('pixels'),miss_pct=100*(1-total('hit')/total('pixels')),
                              rgb_mse=total('rgb_sse')/(3*total('pixels')),cost=total('stencil_cost')/len(records)))
    publish(OUT,'horizon',items)
    compact=[]
    for split,scenes in [('dev',DEV),('train',TRAIN)]:
        for h in [1,2,4,8,16]:
            for a in ['trace','pool','direct','split']:
                subset=[q for q in items if q['h']==h and q['scene'] in scenes and q['arm']==a]
                compact.append(dict(split=split,h=h,arm=a,**averages(subset,('mae_cm','ok10_pct','miss_pct','rgb_mse','cost'))))
    publish(OUT,'effect',compact)


if __name__=='__main__':
    if '--horizon' in sys.argv:horizon()
    else:
        report('--exchange' in sys.argv)
