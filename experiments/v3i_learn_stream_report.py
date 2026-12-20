"""Paired full-frame scores. Original v3h inputs and models remain read-only."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import json

import numpy as np
import torch

from splatgain.seedmap import SeedMap
from experiments.v3h_stream_report import aggregate, METRICS, publish, read


ACTUAL = ('joint', 'diag', 'no_source')
PAST = ('seed', 'v3h_joint', 'v3h_diag')
SCENES = ('1_desk','1_xyz','1_desk2','1_room')


def check(folder, expected, arm, seed, checkpoint):
    sealed, = read(folder/'sealed.csv')
    cfg = json.loads((folder/'done.json').read_text())
    if (cfg != dict(arm=arm, scene=expected['scene'], seed=seed, policy='evidence',
                    model=checkpoint, track=expected['track_sha'])
            or sealed['arm'] != arm or int(sealed['seed']) != seed
            or any(sealed[k] != expected[k] for k in ('track_sha','writes','planned','scene'))):
        raise ValueError('incomparable trajectory or weights')
    model = SeedMap.load(folder/'map.npz')
    uid = np.load(folder/'uid.npy', allow_pickle=False)
    if (model.fingerprint != sealed['output_sha'] or len(model.counts) != int(sealed['points'])
            or len(uid) != len(model.counts) or (np.diff(uid)<=0).any()):
        raise ValueError('wrong saved terminal state')
    rows = read(folder/'events.csv')
    def total(k):
        return sum(int(e[k]) for e in rows)
    if (len(rows) != int(expected['planned']) or total('integrated') != int(expected['writes'])
            or len(set(e['index'] for e in rows)) != len(rows)
            or (arm == 'no_source' and total('revoked'))):
        raise ValueError('timeline or control mismatch')
    for e in rows:
        if (int(e['index'])%8 or int(e['split'])+int(e['accepted_splits'])>16
                or int(e['revoked'])>min(int(e['eligible']), int(e['edited']))
                or sum(int(e[k]) for k in ('keep','edited','drop','split')) != int(e['sites'])):
            raise ValueError('bad action counts')
    return dict(points=len(uid), actions=total('edited')+total('drop')+total('split'),
                accepted=total('accepted'), withdrawn=total('withdrawn'),
                eligible=total('eligible'), revoked=total('revoked'), output_sha=model.fingerprint)


def report(a):
    torch.set_num_threads(1)
    sha = {(r['arm'],int(r['seed'])):r['model_sha256'] for r in read(a.manifest)}
    old = {(r['scene'],r['method'],int(r['seed']),r['readout']):r for r in read(a.previous)}
    rows, stats = [], []
    for scene in a.scenes:
        baseline = a.reference/scene/'seed'
        expected, = read(baseline/'sealed.csv')
        ref = read(baseline/'scores.csv')
        for arm in PAST+ACTUAL:
            for seed in ([0] if arm == 'seed' else a.seeds):
                if arm in ACTUAL:
                    folder = a.maps/scene/f'{arm}_{seed}'
                    receipt = check(folder, expected, arm, seed, sha[arm, seed])
                    scores = read(folder/'scores.csv')
                else:
                    source = arm.removeprefix('v3h_')
                    folder = a.reference/scene/(f'{source}_{seed}' if seed else 'seed')
                    scores = read(folder/'scores.csv')
                for mode in ('raw', 'bounded'):
                    def subset(data):
                        return [r for r in data if r['readout'] == mode]
                    result = aggregate(subset(scores), subset(ref))
                    if arm in PAST:
                        prior = old[scene,source,seed,mode]
                        if (prior['track_sha'] != expected['track_sha'] or
                                any(abs(float(prior[k])-v) > 1.e-9 for k,v in result.items())):
                            raise ValueError('previous comparison changed')
                        receipt = {k:int(prior[k]) for k in ('points','actions','accepted','withdrawn')}
                        receipt.update(eligible=0, revoked=0, output_sha=prior['output_sha'])
                    rows.append(dict(scene=scene, readout=mode, arm=arm, seed=seed, **receipt, **result,
                                     track_sha=expected['track_sha']))
    for mode in ('raw','bounded'):
        for arm in PAST+ACTUAL:
            subset = [r for r in rows if r['arm']==arm and r['readout']==mode]
            n = 1 if arm == 'seed' else len(a.seeds)
            if len(subset) != n*len(a.scenes):
                raise ValueError('unbalanced group')
            stats.append(dict(readout=mode, arm=arm, scenes=len(a.scenes), seeds=n,
                              eligible=sum(r['eligible'] for r in subset),
                              revoked=sum(r['revoked'] for r in subset),
                              **{k:mean(r[k] for r in subset) for k in METRICS}))
    a.out.mkdir(exist_ok=True, parents=True)
    publish(a.out, 'stream_detail', rows)
    publish(a.out, 'stream_macro', stats)
    print('verified', len(rows)//2, 'maps', len(rows), 'readouts', flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    p.add_argument('--seeds', nargs='+', type=int, choices=(11,29,47), default=(11,29,47))
    p.add_argument('--out', type=Path, default=Path('results/v3i/learn'))
    p.add_argument('--previous', type=Path, default=Path('results/v3h/stream_detail.csv'))
    p.add_argument('--manifest', type=Path, default=Path('results/v3i/learn/models.csv'))
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--maps', type=Path, default=Path('maps'))
    report(p.parse_args())
