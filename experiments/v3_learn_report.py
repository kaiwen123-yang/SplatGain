"""Pool paired query rays and report every write. No machine-specific data."""
import argparse
from math import log10
from pathlib import Path
from statistics import mean

from experiments.s9_report import read, save


def summarize(source, target, label, jobs, seeds, scenes):
    pairs = dict(desk=573,xyz=792,desk2=620,room=1352)
    scores,events,summary = [],[],[]
    expected = {}
    for method in jobs:
        for short in scenes:
            scene = '1_'+short
            for seed in (seeds if method not in ('seed','analytic','adam','lm') else [0]):
                job = f'{scene}_{method}_{seed}'
                folder = source/job
                key = dict(group=label,method=method,seed=seed)
                views = read(folder/'scores.csv')
                actions = read(folder/'events.csv')
                if any(row['scene']!=scene for row in views+actions):
                    raise ValueError('mismatched sequence')
                if len(actions)!=(pairs[short]+7)//8:
                    raise ValueError('incomplete event schedule')
                scores.extend(dict(**key,**r) for r in views)
                events.extend(dict(**key,**r) for r in actions)
                for clock in ('arrival','final'):
                    rows = [r for r in views if r['clock'] in (clock,'both')]
                    support = [(r['index'],r['success'],r['all_rays'],r['edge_rays'],
                                r['channels']) for r in rows]
                    if len(support)!=pairs[short]//40:
                        raise ValueError('incomplete query grid')
                    if support!=expected.setdefault(scene,support):
                        raise ValueError('unequal query denominators')
                    good = [r for r in rows if int(r['success'])]
                    def s(k):
                        return sum(float(r[k]) for r in good)
                    def pct(k):
                        return round(100*s(k)/s('all_rays'),6)
                    def a(k):
                        return sum(int(r[k]) for r in actions)
                    if s('hit')+s('all_miss')!=s('all_rays'):
                        raise ValueError('bad hit total')
                    summary.append(dict(**key,scene=scene,clock=clock,queries=len(rows),
                                        scored=len(good),rays=int(s('all_rays')),
                                        points=round(s('points')/len(good),2),
                                        psnr_db=round(10*log10(s('channels')/s('sse')),6),
                                        l1_hit_cm=round(100*s('abs_depth_m')/s('hit'),6),
                                        ok2=pct('all_ok2'),ok5=pct('all_ok5'),
                                        ok10=pct('all_ok10'),near=pct('all_near'),
                                        far=round(100*(s('hit')-s('all_ok10')-s('all_near'))/
                                                  s('all_rays'),6),miss=pct('all_miss'),
                                        edge2=round(100*s('edge_ok2')/s('edge_rays'),6),
                                        writes=a('integrated'),attempted=len(actions),
                                        **{k:a(k) for k in ('keep','edited','drop','split',
                                                            'rejected_birth','request','propagated')}))
    target.mkdir(exist_ok=True,parents=True)
    save(target/'summary.csv',summary)
    save(target/'scores.csv',scores)
    save(target/'events.csv',events)
    for r in summary:
        if r['clock']=='final':
            print(r['scene'],r['method'],r['seed'],r['psnr_db'],r['ok2'],r['ok5'],
                  r['ok10'],r['near'],r['edge2'])


def training(source,target,jobs,seeds):
    curves,summary = [],[]
    for method in jobs:
        for seed in seeds:
            rows = read(source/f'{method}_{seed}'/'steps.csv')
            if [int(r['step']) for r in rows] != list(range(1,len(rows)+1)):
                raise ValueError('missing training steps')
            for i in range(0,len(rows),32):
                chunk = rows[i:i+32]
                curves.append(dict(method=method,seed=seed,first=int(chunk[0]['step']),
                                   last=int(chunk[-1]['step']),
                                   **{k:round(mean(float(r[k]) for r in chunk),8)
                                      for k in chunk[0] if k not in ('scene','state','step')}))
            summary.append(dict(method=method,seed=seed,steps=len(rows),
                                scenes=' '.join(sorted({r['scene'] for r in rows})),
                                loss_first32=mean(float(r['loss']) for r in rows[:32]),
                                loss_last32=mean(float(r['loss']) for r in rows[-32:]),
                                agreement_last32=mean(float(r['agreement']) for r in rows[-32:]),
                                **{k:sum(r['state']==k for r in rows) for k in
                                   ('clean','mid','wrong')}))
    target.mkdir(exist_ok=True,parents=True)
    save(target/'curves.csv',curves)
    save(target/'fit.csv',summary)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('--jobs',nargs='+',required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    p.add_argument('--label',required=True)
    p.add_argument('--dev',nargs='+',default=['desk','xyz'])
    args = p.parse_args()
    if args.label=='fit':
        training(args.source,args.target,args.jobs,args.seeds)
    else:
        summarize(args.source,args.target,args.label,args.jobs,args.seeds,args.dev)
