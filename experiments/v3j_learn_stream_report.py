"""Verify sealed terminal states and dual readouts on the four original fr1 tracks."""
from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from splatgain.seedmap import SeedMap
from splatgain.v3j_learn import ACTIONS, BUDGET
from experiments.v3h_stream_report import aggregate, METRICS, publish, read
from experiments.v3h_learn_report import file_sha
from experiments.v3i_learn_stream_report import check as check_v3i
from experiments.v3j_learn_infer import LABELS, SEEDS
from experiments.v3j_learn_dist_stream import ARMS as DIST
from experiments.v3j_learn_stream import SCENES


METHODS = tuple(dict.fromkeys(['seed','v3i',*(arm for arm,_ in LABELS),*DIST]))
PAIRS = [('seed',0)]+[('v3i',s) for s in SEEDS]+LABELS+[(m,s) for m in DIST for s in SEEDS]


def check_events(rows, reference, points, arm):
    if (not rows or [(r['index'],r['integrated']) for r in rows] !=
            [(r['index'],r['integrated']) for r in reference] or int(rows[-1]['points']) != points):
        raise ValueError('timeline mismatch')
    seen = False
    previous = 0
    for r in rows:
        active = seen and r['integrated']=='1'
        seen = seen or r['integrated']=='1'
        k = BUDGET if active else 0
        if (int(r['index'])%8 or int(r['points']) < previous or int(r['edits'])!=k
                or int(r['sites']) != (204 if active else 0)
                or any(int(r[name]) < 0 for name in ACTIONS)
                or sum(int(r[name]) for name in ACTIONS) != k
                or not 0 <= int(r['restore']) <= int(r['eligible']) <= int(r['sites'])
                or not 0 <= int(r['changed_vs_direct']) <= 2*k
                or (arm in ('direct_no_undo','disable_undo') and int(r['restore']))
                or (arm=='expand' and int(r['broaden'])!=k)
                or (arm=='direct' and int(r['changed_vs_direct']))):
            raise ValueError('invalid edit count, budget or source')
        previous = int(r['points'])


def check(folder, expected, timeline, arm, seed, sha, cal):
    sealed, = read(folder/'sealed.csv')
    scene = expected['scene']
    key = json.loads((folder/'done.json').read_text())
    dist = arm in DIST
    stem = 'v3j_learn_dist' if dist else 'v3j_learn'
    receipt = dict(arm=arm, seed=seed, scene=scene, model=sha, track=expected['track_sha'],
                   implementation=file_sha(Path('src/splatgain/v3j_learn.py')),
                   inference=file_sha(Path(f'experiments/{stem}_infer.py')),
                   stream=file_sha(Path(f'experiments/{stem}_stream.py')), device='cuda',budget=BUDGET)
    if dist:
        selected, = [r for r in read(cal) if r['arm']==arm and int(r['seed'])==seed and r['selected']=='1']
        receipt.update(weight=float(selected['weight']), calibration=file_sha(cal),
                       distribution=file_sha(Path('src/splatgain/v3j_learn_distribution.py')))
        if selected['model_sha256']!=sha:
            raise ValueError('wrong calibrated checkpoint')
    if (receipt!=key or any(expected[k]!=sealed[k] for k in ('scene','track_sha','writes','planned'))
            or sealed['arm']!=arm or int(sealed['seed'])!=seed):
        raise ValueError('different trajectory, inference or model')
    restored = SeedMap.load(folder/'map.npz')
    points = len(restored.counts)
    if (restored.fingerprint!=sealed['output_sha'] or points!=int(sealed['points'])
            or restored.frames!=int(expected['writes']) or not np.isfinite(restored.field.center.numpy()).all()
            or not all(torch.isfinite(t).all() for t in vars(restored.field).values())):
        raise ValueError('invalid terminal snapshot')
    events = read(folder/'events.csv')
    check_events(events, timeline, points, arm)
    def total(name):
        return sum(int(r[name]) for r in events)
    return dict(points=points, actions=total('edits'), accepted=0, withdrawn=0, eligible=total('eligible'),
                revoked=total('restore'), output_sha=sealed['output_sha'], narrow=total('narrow'),
                broaden=total('broaden'), refit=total('refit'), changed_vs_direct=total('changed_vs_direct'))


def summarize(rows, arms):
    stats = []
    for mode in ('raw','bounded'):
        for arm in arms:
            group = [r for r in rows if r['arm']==arm and r['readout']==mode]
            expected = {(s,seed) for s in SCENES for m,seed in PAIRS if m==arm}
            if len(group)!=len(expected) or {(r['scene'],r['seed']) for r in group}!=expected:
                raise ValueError('incomplete paired terminal comparison')
            def total(k):
                return sum(r[k] for r in group)
            averages = {k:mean(r[k] for r in group) for k in METRICS}
            if not all(isfinite(v) for v in averages.values()):
                raise ValueError('nonfinite readout')
            stats.append(dict(readout=mode, arm=arm, scenes=len(SCENES), seeds=len(group)//len(SCENES),
                              eligible=total('eligible'), revoked=total('revoked'), **averages))
    return stats


def paired(rows, arms):
    lookup = {(r['arm'],r['seed'],r['scene'],r['readout']):r for r in rows}
    pairs = []
    for mode in ('raw','bounded'):
        for name in ('joint','distribution'):
            if name not in arms:
                continue
            for ref in arms:
                if ref==name:
                    continue
                groups = []
                for scene in SCENES:
                    for seed in SEEDS:
                        a = lookup[name,seed,scene,mode]
                        b = lookup[ref,seed if (ref, seed) in PAIRS else 0,scene,mode]
                        if a['track_sha']!=b['track_sha'] or a['valid']!=b['valid'] or a['queries']!=b['queries']:
                            raise ValueError('unmatched comparison')
                        groups.append((a,b))
                def delta(k, sign=1):
                    return [sign*(a[k]-b[k]) for a,b in groups]
                z = delta('mae_cm',-10.)
                acc = delta('ok10_pct')
                rgb = delta('psnr')
                pairs.append(dict(readout=mode, arm=name, reference=ref, pairs=len(z),
                                  depth_gain_mm=mean(z), depth_wins=sum(d>0 for d in z),
                                  ok10_gain_pp=mean(acc), ok10_wins=sum(d>0 for d in acc),
                                  rgb_gain_db=mean(rgb), rgb_wins=sum(d>0 for d in rgb),
                                  miss_reduction_pp=mean(delta('miss_pct',-1)),
                                  joint_wins=sum(d>0 and p>0 and c>0 for d,p,c in zip(z,acc,rgb,strict=True))))
    return pairs


def report(a):
    torch.set_num_threads(1)
    sha = {(r['arm'],int(r['seed'])):r['model_sha256'] for subset in (a.manifest, a.manifest/'exploratory')
           for r in read(subset/'decisions.csv')}
    historical = {(r['scene'],r['arm'],int(r['seed']),r['readout']):r
                  for r in read(a.previous/'stream_detail.csv')}
    old_sha = {int(r['seed']):r['model_sha256'] for r in read(a.previous/'models.csv') if r['arm']=='joint'}
    rows = []
    for scene in SCENES:
        ref = a.root/'v3h_maps'/scene/'seed'
        baseline, = read(ref/'sealed.csv')
        timeline = read(ref/'events.csv')
        reference = read(ref/'scores.csv')
        if (baseline['track_sha']!=file_sha(a.root/'tracks'/f'{scene}.csv')
                or baseline['output_sha']!=SeedMap.load(ref/'map.npz').fingerprint
                or len(timeline)!=int(baseline['planned'])
                or sum(int(r['integrated']) for r in timeline)!=int(baseline['writes'])):
            raise ValueError('invalid reference')
        for arm, seed in PAIRS:
            if arm not in a.arms:
                continue
            if arm in ('seed','v3i'):
                folder = ref if arm=='seed' else a.root/'v3i'/'maps'/scene/f'joint_{seed}'
                if arm=='v3i':
                    check_v3i(folder,baseline,'joint',seed,old_sha[seed])
            else:
                folder = a.root/'maps'/scene/f'{arm}_{seed}'
                receipt = check(folder, baseline, timeline, arm, seed, sha[arm,seed],
                                a.manifest/'exploratory'/'calibration.csv')
            scores = read(folder/'scores.csv')
            if len(scores)!=len(reference) or len({(r['index'],r['readout']) for r in scores})!=len(scores):
                raise ValueError('incomplete or duplicate queries')
            for mode in ('raw','bounded'):
                def select(items):
                    return [r for r in items if r['readout']==mode]
                result = aggregate(select(scores), select(reference))
                if arm in ('seed','v3i'):
                    prior = historical[scene,'joint' if arm=='v3i' else 'seed',seed,mode]
                    sealed, = read(folder/'sealed.csv')
                    if (prior['output_sha']!=sealed['output_sha'] or prior['track_sha']!=baseline['track_sha']
                            or any(abs(float(prior[k])-v)>1.e-9 for k,v in result.items())):
                        raise ValueError('v3i readout changed')
                    receipt = {k:int(prior[k]) for k in ('points','actions','accepted','withdrawn','eligible','revoked')}
                    receipt.update(output_sha=prior['output_sha'],narrow='',broaden='',refit='',changed_vs_direct='')
                rows.append(dict(scene=scene, readout=mode, arm=arm, seed=seed, **receipt, **result,
                                 track_sha=baseline['track_sha']))
        print('verified', scene, flush=True)
    stats = summarize(rows, a.arms)
    pairs = paired(rows, a.arms)
    a.out.mkdir(parents=True, exist_ok=True)
    publish(a.out, 'stream_detail', rows)
    publish(a.out, 'stream_macro', stats)
    publish(a.out, 'stream_pairs', pairs)
    print('complete', len(rows)//2, 'maps', sum(r['queries'] for r in rows), 'views')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--previous', type=Path, default=Path('results/v3i/learn'))
    p.add_argument('--manifest', type=Path, default=Path('results/v3j/learn'))
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn'))
    p.add_argument('--arms', nargs='+', choices=METHODS, default=METHODS)
    args=p.parse_args()
    if (set(args.arms)!=set(METHODS) and args.out==args.manifest) or len(set(args.arms))!=len(args.arms):
        p.error('use a separate directory for a subset and avoid duplicate names')
    report(args)
