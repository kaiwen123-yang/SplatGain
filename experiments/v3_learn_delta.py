"""Per-seed and arithmetic-mean contrasts from matching replay tables."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from experiments.s9_report import read,save

METRICS = ('psnr_db','l1_hit_cm','ok2','ok5','ok10','near','far','miss','edge2',
           'points','edited','drop','split','keep','request','propagated')


def load(paths):
    groups = {}
    for path in paths:
        by_job = defaultdict(list)
        support = defaultdict(list)
        for e in read(path/'events.csv'):
            key = e['scene'],e['method'],int(e['seed'])
            by_job[key].append((e['index'],e['integrated']))
        for r in read(path/'scores.csv'):
            key = r['scene'],r['method'],int(r['seed'])
            support[key].append((r['index'],r['success'],r['clock'],r['rgb_time'],
                                 r['channels'],r['all_rays'],r['edge_rays']))
        for r in read(path/'summary.csv'):
            key = r['scene'],r['method'],int(r['seed'])
            group = key+(r['clock'],)
            if group in groups or not by_job[key] or not support[key]:
                raise ValueError('duplicate or empty replay')
            groups[group] = r,by_job[key],support[key]
    return groups


def paired(args):
    reference = load(args.reference)
    new = load(args.treatment)
    changes,metrics = [],[]
    index = defaultdict(list)
    for (scene,arm,seed,clock),(x,events,scores) in sorted(new.items()):
        y,original,queries = reference[scene,args.base or arm,seed,clock]
        if original!=events or queries!=scores:
            raise ValueError('unequal query or sensor denominator')
        row = dict(scene=scene,arm=arm,seed=seed,clock=clock,
                   **{k:round(float(x[k])-float(y[k]),6) for k in METRICS})
        changes.append(row)
        index[scene,arm,clock].append(row)
    for (scene,arm,clock),rows in sorted(index.items()):
        seeds = sorted(r['seed'] for r in rows)
        if seeds!=sorted(args.seeds):
            raise ValueError(f'incomplete paired seeds {seeds}')
        metrics.append(dict(scene=scene,arm=arm,clock=clock,runs=len(rows),
                       ok2_wins=sum(r['ok2']>0 for r in rows),
                       ok2_min=min(r['ok2'] for r in rows),ok2_max=max(r['ok2'] for r in rows),
                       **{k:round(mean(r[k] for r in rows),6) for k in METRICS}))
        if clock=='final':
            print(scene,arm,*(metrics[-1][k] for k in
                    ('ok2','ok2_wins','ok5','ok10','near','psnr_db','points')))
    save(args.output/'delta.csv',changes)
    save(args.output/'delta_mean.csv',metrics)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,nargs='+',required=True)
    p.add_argument('--treatment',type=Path,nargs='+',required=True)
    p.add_argument('--base',help='compare every treatment to this one architecture')
    p.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    p.add_argument('--output',type=Path,required=True)
    paired(p.parse_args())
