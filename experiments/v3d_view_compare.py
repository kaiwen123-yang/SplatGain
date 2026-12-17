"""Pair the two independent maps by held view and compare RGB with 2 cm accuracy."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from experiments.v3b_report import read, save
from experiments.v3d_run import ORDER
from experiments.v3d_verify import BASE, check
from splatgain.v3.metrics import pool


def compare(scene, sg, go):
    for k in ('index', 'status', 'valid', 'channels'):
        if sg[k] != go[k]:
            raise ValueError(f'{scene} unpaired {k}')
    row = dict(scene=scene, index=int(sg['index']), status=sg['status'])
    if row['status'] == 'no_reference':
        return row
    if row['status'] != 'ok' or int(sg['valid']) <= 0:
        raise ValueError('invalid held view')
    for v in (sg, go):
        if sum(int(v[k]) for k in ('near', 'far', 'miss', 'ok10')) != int(v['valid']):
            raise ValueError('incomplete depth partition')
    a, b = pool([sg]), pool([go])
    gains = (a['psnr_db'] - b['psnr_db'], a['ssim'] - b['ssim'],
             b['lpips_squeeze'] - a['lpips_squeeze'])
    row['rgb'] = 'sg' if min(gains) > 0 else 'go' if max(gains) < 0 else 'mixed'
    delta = int(sg['ok2']) - int(go['ok2'])
    row['geometry2'] = 'sg' if delta > 0 else 'go' if delta < 0 else 'tie'
    row['valid'] = int(sg['valid'])
    for key in ('psnr_db', 'ssim', 'lpips_squeeze', 'ok2_pct', 'ok5_pct', 'ok10_pct',
                'hit_l1_cm', 'near_pct', 'far_pct', 'miss_pct', 'mean_points'):
        for arm, stats in (('sg', a), ('go', b)):
            row[f'{arm}_{key}'] = stats[key]
    return row


def counts(scene, rows):
    groups = Counter((v['rgb'], v['geometry2']) for v in rows if v['status'] == 'ok')
    result = dict(scene=scene, queries=len(rows), scored=groups.total(),
                  no_reference=len(rows) - groups.total())
    for rgb in ('sg', 'go', 'mixed'):
        for depth in ('sg', 'go', 'tie'):
            result[f'rgb_{rgb}_ok2_{depth}'] = groups[rgb, depth]
    return result


def collect():
    views, summary = [], []
    for scene in ORDER:
        folder = BASE / scene
        check(folder, scene)
        source = [r for r in read(folder / 'views.csv') if r['mode'] == 'depth']
        arms = [[r for r in source if r['arm'] == arm] for arm in ('sg', 'stereo')]
        pairs = [compare(scene, a, b) for a, b in zip(*arms, strict=True)]
        views.extend(pairs)
        summary.append(counts(scene, pairs))
    summary.append(counts('all', views))
    return views, summary


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    views, summary = collect()
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'paired_views.csv', views)
    save(out / 'counts.csv', summary)
