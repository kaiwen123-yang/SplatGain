"""Validate common ray grids and summarize the ten frozen v3i interventions."""
from argparse import ArgumentParser
import csv
from math import log10, isfinite
from pathlib import Path
from statistics import mean


LABELS = ('joint', 'joint_full', 'joint_no_undo', 'diag', 'no_source', 'no_revision',
          'wrong_source', 'plain', 'v3h_joint', 'v3h_diag')


def summary(rows, scene, mm, name, seed):
    def total(k):
        return sum(float(r[k]) for r in rows)
    n, rays = total('valid'), total('rays')
    return dict(scene=scene, magnitude_mm=mm, arm=name, seed=seed, windows=len(rows),
                valid=int(n), rays=int(rays), revoke=int(total('revoke')),
                gain=total('gain_sum')/n, repair_pct=100*total('repair')/n, harm_pct=100*total('harm')/n,
                hit_pct=100*total('hits')/rays, base_hit_pct=100*total('base_hits')/rays,
                hit_mae_mm=1000*total('z_abs_m')/total('hits'),
                base_mae_mm=1000*total('base_z_abs_m')/total('base_hits'),
                psnr=10*log10(3*rays/total('rgb_sse')), base_psnr=10*log10(3*rays/total('base_rgb_sse')))


def verify(rows, num):
    keys = set()
    fixed = {}
    for r in rows:
        key = (int(r['index']), int(r['magnitude_mm']), r['arm'], int(r['seed']))
        if (key in keys or key[0]%40 != 32 or key[1] not in (0,15,40)
                or key[2] not in LABELS or key[3] not in (11,29,47)
                or sum(int(r[k]) for k in ('keep','edited','drop','split')) != 204
                or int(r['revoke'])>int(r['edited']) or int(r['split'])>16
                or any(not isfinite(float(v)) for k,v in r.items() if k not in ('scene','arm'))):
            raise ValueError('invalid frozen branch')
        keys.add(key)
        witness = tuple(r[k] for k in ('valid','rays','base_hits','base_z_abs_m','base_rgb_sse'))
        if fixed.setdefault(key[:2], witness) != witness:
            raise ValueError('mismatched base or support')
        if key[2] in ('joint_no_undo','no_source','v3h_joint','v3h_diag') and int(r['revoke']):
            raise ValueError('control retracted a source')
    if len(keys) != num*90 or len(fixed) != num*3 or len({k[0] for k in keys}) != num:
        raise ValueError('missing arms')


def run(folder):
    data = []
    for scene, count in (('desk',14), ('xyz',19)):
        with (folder/f'{scene}.csv').open() as f:
            rows = list(csv.DictReader(f))
        if any(r['scene'] != scene for r in rows):
            raise ValueError('inconsistent scene')
        verify(rows, count)
        for mm in (0, 15, 40):
            for arm in LABELS:
                for seed in (11, 29, 47):
                    subset = [r for r in rows if (r['arm'], int(r['seed']), int(r['magnitude_mm']))
                              == (arm, seed, mm)]
                    data.append(summary(subset, scene, mm, arm, seed))
    for mm in (0, 15, 40):
        for arm in LABELS:
            cells = [r for r in data if r['arm']==arm and r['magnitude_mm']==mm and r['scene']!='macro']
            if len(cells) != 6:
                raise ValueError('missing scene or seed')
            pooled = dict(scene='macro', magnitude_mm=mm, arm=arm, seed='all')
            for k in list(cells[0])[4:]:
                op = sum if k in ('windows','valid','rays','revoke') else mean
                pooled[k] = op(r[k] for r in cells)
            data.append(pooled)
    with (folder/'hard.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


if __name__ == '__main__':
    a = ArgumentParser(description=__doc__)
    a.add_argument('folder', type=Path, default=Path('results/v3i/learn'), nargs='?')
    run(a.parse_args().folder)
