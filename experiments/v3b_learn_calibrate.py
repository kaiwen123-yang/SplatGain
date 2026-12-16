"""Camera utility calibration with strict chronological availability checks.

No query observations enter fit() or forecasts(). Frozen counterfactual
maps are selected only after all predicted choices have been fixed.
"""
from argparse import ArgumentParser
from collections import defaultdict,deque
from math import fsum
from pathlib import Path
from statistics import mean

from experiments.s9_report import read,save
from experiments.v3b_learn_report import pool


def fit(pairs,prior=0.):
    """Unit-slope interval, bounded interpolation. Zero is a strong control.

    The streaming version shrinks slope and intercept toward zero with one
    squared unit of prior information each, using mm-equivalent units.
    """
    if not pairs:
        return 0.,0.
    n = len(pairs)+prior
    xx = fsum(x*x for x,_ in pairs)+prior
    sx = fsum(x for x,_ in pairs)
    sy = fsum(y for _,y in pairs)
    xy = fsum(x*y for x,y in pairs)
    slope = (n*xy-sx*sy)/max(1.e-12,n*xx-sx*sx)
    slope = max(0.,min(1.,slope))
    return slope,(sy-slope*sx)/n


def forecasts(records,training):
    ordered = sorted(records,key=lambda r:int(r['index']))
    trained = fit([(float(r['camera_hat']),float(r['camera_true'])) for r in training])
    history = deque(maxlen=8)
    last = -1
    rows = []
    for r in ordered:
        i = int(r['index'])
        if last>=i:
            raise ValueError('camera labels not yet observable')
        x = float(r['camera_hat'])
        online = fit(history,1.)
        options = [('zero',(0.,0.)),('direct',(1.,0.)),('train_affine',trained),
                   ('past_ridge',online)]
        estimates = [(name,a,b,a*x+b) for name,(a,b) in options]
        # Only after computing every current score may this example be logged.
        y = float(r['camera_true'])
        if int(r['valid'])<=0:
            raise ValueError('no usable sensor witness')
        for mode,a,b,score in estimates:
            rows.append(dict(scene=r['scene'],seed=int(r['seed']),index=i,
                        policy=mode,slope=a,bias=b,score=score,source=r['ids_sha'],
                        prior_count=len(history),prior_last=last,measured=y,
                        accept=int(score>0),gain=y if score>0 else 0.,
                        mae=abs(score-y),direction=int((score>0)==(y>0))))
        history.append((x,y))
        # The longest witness is 4 accepted keyframes in these complete tracks.
        # Reserve all 32 paired steps even if the sequence ends earlier.
        last = i+32
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['scene'],r['policy']].append(r)
    table = []
    for (scene,policy),rs in sorted(groups.items()):
        table.append(dict(scene=scene,policy=policy,windows=len(rs),
                          accepted=sum(r['accept'] for r in rs),matches=sum(r['direction'] for r in rs),
                          **{k:mean(r[k] for r in rs) for k in ('score','measured','gain','mae')}))
    return table


def select(rows,source):
    table = []
    for scene in sorted({r['scene'] for r in rows}):
        indices = [r for r in rows if r['scene']==scene]
        all_scores = read(source/scene[2:]/'scores.csv')
        lookup = {(int(r['index']),r['arm'],r['readout']):r for r in all_scores}
        if len(lookup)!=len(all_scores):
            raise ValueError('duplicate map score')
        for seed in (11,29,47):
            for mode in ('zero','direct','train_affine','past_ridge'):
                chosen = [r for r in indices if r['seed']==seed and r['policy']==mode]
                for readout in ('raw','bounded'):
                    selected,control = [],[]
                    for r in chosen:
                        t = r['index']
                        name = f'geo_{seed}'
                        label = name+('_force_pose' if r['accept'] else '_no_pose')
                        item = lookup[t,label,readout]
                        if r['source']!=item['ids_sha']:
                            raise ValueError('different proposal set')
                        if mode=='direct' and item['output_sha']!=lookup[t,name,readout]['output_sha']:
                            raise ValueError('direct choice did not reproduce physical output')
                        selected.append(item)
                        control.append(lookup[t,'seed',readout])
                    table.append(dict(scene=scene,seed=seed,policy=mode,readout=readout,
                                      accepted=sum(r['accept'] for r in chosen),
                                      **pool(selected,control)))
    return table


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('predict','check'))
    p.add_argument('--source',type=Path,default=Path('work/learn/frozen'))
    p.add_argument('--fit',type=Path,default=Path('work/learn/fit'))
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    routes = []
    for scene in ('desk','xyz'):
        source = read(args.source/scene/'forecast.csv')
        for seed in (11,29,47):
            rows = [r for r in source if int(r['seed'])==seed and r['method']=='geo']
            training = read(args.fit/f'geo_{seed}'/'steps.csv')
            routes += forecasts(rows,training)
    if args.mode=='predict':
        save(args.output/'choices.csv',routes)
        results = aggregate(routes)
        save(args.output/'summary.csv',results)
        for row in results:
            print(row)
    else:
        old = read(args.output/'choices.csv')
        if len(old)!=len(routes) or any(
                str(r[k])!=old[j][k] for j,r in enumerate(routes) for k in r):
            raise ValueError('predictions changed after unsealing')
        save(args.output/'maps.csv',select(routes,args.source))
