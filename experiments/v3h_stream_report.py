"""Paired terminal audit. Keep each map and use equal scene weights within seeds."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

SCENES=('1_desk','1_desk2','1_room','1_xyz')
METHODS=('joint','diag','plain','mlp','no_history','wrong_history')
LABELS=[('seed',0)]+[(m,s) for s in (11,29,47) for m in METHODS]
METRICS=('mae_cm','common_gain_mm','ok2_pct','ok10_pct','edge2_pct','miss_pct',
         'near_pct','far_pct','penalty_cm','psnr','points','actions','accepted','withdrawn')


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def aggregate(rows,reference):
    if not rows or len(rows)!=len(reference):
        raise ValueError('unequal coverage')
    total=lambda k:sum(int(r[k]) for r in rows)
    value=lambda k:math.fsum(float(r[k]) for r in rows)
    for row,base in zip(rows,reference,strict=True):
        for k in ('index','readout','all_rays','edge_rays','channels','scored'):
            if row[k]!=base[k] or row['scored']!='1':
                raise ValueError('changed readout')
        if (int(row['index'])%40!=39 or int(row['hit'])+int(row['all_miss'])!=int(row['all_rays'])
                or int(row['all_ok2'])-int(base['all_ok2'])!=int(row['repairs2'])-int(row['harms2'])):
            raise ValueError('ray accounting error')
    n=total('all_rays')
    result=dict(queries=len(rows),valid=n,common=total('common'),
                mae_cm=100*value('abs_m')/total('hit'),
                common_gain_mm=1000*(value('ref_common_abs_m')-value('common_abs_m'))/total('common'),
                ok2_pct=100*total('all_ok2')/n,ok10_pct=100*total('all_ok10')/n,
                edge2_pct=100*total('edge_ok2')/total('edge_rays'),miss_pct=100*total('all_miss')/n,
                near_pct=100*total('all_near')/n,far_pct=100*total('far')/n,
                penalty_cm=100*(value('abs_m')+total('all_miss'))/n,
                psnr=10*math.log10(total('channels')/value('sse')),
                fixed=total('repairs2'),broken=total('harms2'))
    if not all(map(math.isfinite,result.values())):
        raise ValueError('invalid score')
    return result


def publish(folder,key,rows):
    target=folder/f'{key}.csv'
    with target.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    target.with_suffix('.tmp').replace(target)


def report(root,manifest,out):
    ids={(r['arm'],int(r['seed'])):r['model_sha256'] for r in read(manifest)}
    if set(ids)!=set(LABELS[1:]):
        raise ValueError('wrong training list')
    detail=[]
    for scene in SCENES:
        base=root/scene/'seed'
        ref=read(base/'scores.csv')
        expected,=read(base/'sealed.csv')
        for name,seed in LABELS:
            folder=root/scene/(f'{name}_{seed}' if seed else 'seed')
            seal,=read(folder/'sealed.csv')
            cfg=json.loads((folder/'done.json').read_text())
            if (cfg!=dict(arm=name,seed=seed,scene=scene,model=ids.get((name,seed),''),
                          track=expected['track_sha'])
                    or any(expected[k]!=seal[k] for k in ('track_sha','writes','planned','scene'))
                    or seal['arm']!=name or int(seal['seed'])!=seed):
                raise ValueError('unequal stream or checkpoint mismatch')
            events=read(folder/'events.csv')
            if len(events)!=int(seal['planned']) or sum(int(e['integrated']) for e in events)!=int(seal['writes']):
                raise ValueError('incomplete updates')
            for e in events:
                if (int(e['index'])%8!=0 or int(e['split'])+int(e['accepted_splits'])>16
                        or sum(int(e[k]) for k in ('keep','edited','drop','split'))!=int(e['sites'])):
                    raise ValueError('invalid action log')
            total=lambda key:sum(int(e[key]) for e in events)
            records=read(folder/'scores.csv')
            for mode in ('raw','bounded'):
                group=lambda a:[r for r in a if r['readout']==mode]
                result=aggregate(group(records),group(ref))
                detail.append(dict(scene=scene,method=name,seed=seed,readout=mode,
                    writes=seal['writes'],planned=seal['planned'],points=int(seal['points']),
                    actions=total('edited')+total('drop')+total('split'),splits=total('split'),
                    accepted=total('accepted'),withdrawn=total('withdrawn'),expired=seal['pending_tail'],
                    **result,track_sha=seal['track_sha'],output_sha=seal['output_sha']))
    macro=[]
    for mode in ('bounded','raw'):
        for name in ('seed',)+METHODS:
            group=[r for r in detail if r['method']==name and r['readout']==mode]
            average={k:mean(r[k] for r in group) for k in METRICS}
            if len(group)!=(4 if name=='seed' else 12):
                raise ValueError('wrong pair count')
            macro.append(dict(readout=mode,method=name,scenes=4,seeds=len(group)//4,**average))
    out.mkdir(exist_ok=True,parents=True)
    publish(out,'stream_detail',detail)
    publish(out,'stream_macro',macro)
    print('verified',len(detail)//2,'persistent maps',sum(r['queries'] for r in detail),'readouts',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','manifest','out'):
        p.add_argument(k,type=Path)
    report(**vars(p.parse_args()))
