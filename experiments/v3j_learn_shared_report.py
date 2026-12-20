"""Audit the exploratory direct-ID branch separately from the original sweep."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

import torch

from splatgain.seedmap import SeedMap
from experiments.v3h_learn_report import file_sha
from experiments.v3h_stream_report import aggregate, publish, read
from experiments.v3j_learn_infer import SEEDS
from experiments.v3j_learn_stream import SCENES
from experiments.v3j_learn_stream_report import check_events


def report(root,out):
    torch.set_num_threads(1)
    historical = {(r['scene'],r['arm'],int(r['seed']),r['readout']):r for r in read(out/'stream_detail.csv')}
    manifests = {int(r['seed']):r['model_sha256'] for r in read(out/'models.csv') if r['arm']=='joint'}
    detail = []
    for scene in SCENES:
        origin = root/'v3h_maps'/scene/'seed'
        timeline = read(origin/'events.csv')
        ref = read(origin/'scores.csv')
        track = file_sha(root/'tracks'/f'{scene}.csv')
        for seed in SEEDS:
            folder = root/'maps'/scene/f'shared_{seed}'
            key = json.loads((folder/'done.json').read_text())
            receipt = dict(arm='shared', seed=seed, scene=scene, model=manifests[seed], track=track,
                           inference=file_sha(Path('experiments/v3j_learn_infer.py')),
                           implementation=file_sha(Path('src/splatgain/v3j_learn.py')),
                           cross=file_sha(Path('experiments/v3j_learn_cross.py')),
                           stream=file_sha(Path('experiments/v3j_learn_shared.py')), device='cuda', budget=64)
            sealed, = read(folder/'sealed.csv')
            model = SeedMap.load(folder/'map.npz')
            events = read(folder/'events.csv')
            if (key!=receipt or sealed['scene']!=scene or int(sealed['seed'])!=seed or sealed['arm']!='shared'
                    or track!=sealed['track_sha'] or model.fingerprint!=sealed['output_sha']
                    or int(sealed['points'])!=len(model.counts) or len(events)!=int(sealed['planned'])
                    or model.frames!=sum(int(r['integrated']) for r in events)
                    or model.frames!=int(sealed['writes'])
                    or any(not 0<=int(r['changed_vs_direct'])<=int(r['overlap'])<=int(r['edits']) for r in events)):
                raise ValueError('wrong action receipt')
            check_events(events,timeline,len(model.counts),'shared')
            def total(k):
                return sum(int(r[k]) for r in events)
            raw = read(folder/'scores.csv')
            if len(raw)!=len(ref) or len({(r['index'],r['readout']) for r in raw})!=len(ref):
                raise ValueError('missing output')
            for mode in ('raw','bounded'):
                def select(rows):
                    return [r for r in rows if r['readout']==mode]
                stats = aggregate(select(raw),select(ref))
                direct = historical[scene,'direct',0,mode]
                if (direct['track_sha']!=track or int(direct['valid'])!=stats['valid']
                        or int(direct['queries'])!=stats['queries'] or int(direct['actions'])!=total('edits')):
                    raise ValueError('unmatched direct baseline')
                detail.append(dict(scene=scene,seed=seed,readout=mode,actions=total('edits'),
                                   overlap=total('overlap'),changed=total('changed_vs_direct'),
                                   eligible=total('eligible'),revoked=total('restore'),points=len(model.counts),
                                   **stats,track_sha=track,output_sha=model.fingerprint))
    summary = []
    for mode in ('raw','bounded'):
        group = [r for r in detail if r['readout']==mode]
        for arm in ('direct','joint','seed','v3i','distribution','dist_mlp'):
            ref = [historical[r['scene'],arm,0 if arm in ('direct','seed') else r['seed'],mode] for r in group]
            def difference(key,factor):
                return [factor*(r[key]-float(b[key])) for r,b in zip(group,ref,strict=True)]
            depth = difference('mae_cm',-10.)
            acc = difference('ok10_pct',1.)
            rgb = difference('psnr',1.)
            summary.append(dict(readout=mode,reference=arm,pairs=len(group),
                                **{k:mean(r[k] for r in group) for k in
                                   ('mae_cm','ok10_pct','miss_pct','edge2_pct','psnr','penalty_cm','points')},
                                **{k:sum(r[k] for r in group) for k in ('actions','overlap','changed','revoked')},
                                depth_gain_mm=mean(depth),depth_wins=sum(v>0 for v in depth),
                                ok10_gain_pp=mean(acc),ok10_wins=sum(v>0 for v in acc),
                                rgb_gain_db=mean(rgb),rgb_wins=sum(v>0 for v in rgb),
                                joint_wins=sum(x>0 and y>0 and z>0 for x,y,z in zip(depth,acc,rgb,strict=True))))
    publish(out,'shared_detail',detail)
    publish(out,'shared_pairs',summary)
    print('verified',len(detail)//2,'maps',sum(r['queries'] for r in detail),'views')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn'))
    a = p.parse_args()
    report(a.root,a.out)
