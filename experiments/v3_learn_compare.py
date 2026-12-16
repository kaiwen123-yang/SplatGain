"""Compare trained arms with controls after verifying all query and write times."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from experiments.s9_report import read,save

MEASURES = ('psnr_db','l1_hit_cm','ok2','ok5','ok10','near','far','miss','edge2','points')
COUNTS = ('keep','edited','drop','split','rejected_birth','request','propagated')
BASE = ('seed','analytic','adam','lm')


def join(inputs):
    rows,frames,views = {},{},{}
    for source in inputs:
        tables = {}
        for table in ('events','scores','summary'):
            tables[table] = read(source/f'{table}.csv')
        for row in tables['summary']:
            key = row['scene'],row['clock'],row['method'],int(row['seed'])
            if key in rows:
                raise ValueError('duplicate aggregate')
            rows[key] = row
        for row in tables['events']:
            key = row['scene'],row['method'],int(row['seed'])
            item = int(row['index']),int(row['integrated'])
            frames.setdefault(key,[]).append(item)
            edited = sum(int(row[k]) for k in ('keep','drop','split','edited'))
            if row['arm']!='seed' and item[0] and item[1]:
                if edited!=(int(row['tokens'])-1)//5 or int(row['split'])>256:
                    raise ValueError('invalid candidate or split count')
        for row in tables['scores']:
            key = row['scene'],row['method'],int(row['seed'])
            item = tuple(row[k] for k in ('index','clock','success','rgb_time','all_rays',
                                         'edge_rays','channels'))
            views.setdefault(key,[]).append(item)
    for key,steps in frames.items():
        ref = key[0],'seed',0
        if frames[ref]!=steps or views[ref]!=views[key]:
            raise ValueError(f'unequal observation support at {key}')
    return rows


def compare(inputs,target):
    rows = join(inputs)
    paired,groups,pooled = [],defaultdict(list),[]
    for (scene,clock,arm,seed),r in rows.items():
        groups[scene,clock,arm].append(r)
        if arm!='geo':
            continue
        for alt in (*BASE,'mlp','plain'):
            b = rows[scene,clock,alt,0 if alt in BASE else seed]
            pair = dict(scene=scene,clock=clock,seed=seed,relative_to=alt,
                        **{m:round(float(r[m])-float(b[m]),6) for m in MEASURES})
            paired.append(pair)
    for (scene,clock,arm),arms in groups.items():
        def values(k):
            return [float(r[k]) for r in arms]
        row = dict(scene=scene,clock=clock,arm=arm,runs=len(arms),
                   scored=arms[0]['scored'],queries=arms[0]['queries'],
                   attempted=arms[0]['attempted'],writes=arms[0]['writes'])
        for k in MEASURES:
            row[k] = round(mean(values(k)),6)
        row.update(ok2_min=min(values('ok2')),ok2_max=max(values('ok2')),
                   ok2_median=median(values('ok2')))
        for k in COUNTS:
            row[k] = round(mean(values(k)),3)
        pooled.append(row)
    save(target/'paired.csv',paired)
    save(target/'mean.csv',pooled)
    for r in sorted(pooled,key=lambda x:(x['scene'],x['arm'])):
        if r['clock']=='final':
            print(r['scene'],r['arm'],r['runs'],r['psnr_db'],r['ok2'],r['near'],r['split'])


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,nargs='+',required=True)
    p.add_argument('--target',type=Path,required=True)
    a = p.parse_args()
    compare(a.inputs,a.target)
