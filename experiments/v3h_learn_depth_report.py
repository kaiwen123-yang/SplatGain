"""Check all six-layer rows against the earlier hard-write study, then compare depths."""
from argparse import ArgumentParser
import csv
import math
from pathlib import Path
from statistics import mean


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def receipts(inputs, out):
    import torch
    models = []
    for d in (6, 12, 24):
        for arm in ('joint', 'diag'):
            for s in (11, 29, 47):
                x = torch.load(inputs/f'{d}_{arm}_{s}.pt', weights_only=True, map_location='cpu')
                meta = x['meta']
                if (meta['depth'], meta['arm'], meta['seed'], len(x['outputs'])) != (d, arm, s, 33):
                    raise ValueError('inconsistent model outputs')
                models.append(meta)
    write(out/'depth_models.csv', models)


def merge(inputs, out, d):
    rows = [r for scene in ('desk', 'xyz') for r in read(inputs/f'{d}_{scene}.csv')]
    if len(rows) != 198:
        raise ValueError('incomplete pairing')
    write(out/f'depth{d}.csv', rows)


def validate(rows, reference, depth):
    expected = {(r['scene'], r['index'], r['method'], r['seed']):r for r in reference
                if r['method'] in ('joint', 'diag')}
    observed = {(r['scene'], r['index'], r['arm'], r['seed']):r for r in rows}
    if len(expected) != 198 or set(expected) != set(observed) or len(rows) != 198:
        raise ValueError('inconsistent development design')
    for key, r in observed.items():
        baseline = expected[key]
        if (int(r['depth']) != depth or r['valid'] != baseline['valid']
                or sum(int(r[k]) for k in ('keep', 'edited', 'drop', 'split')) != 204
                or not 0 <= int(r['split']) <= 16 or int(r['deferred']) > int(r['keep'])
                or int(r['harm'])+int(r['repair']) > int(r['valid'])
                or any(not math.isfinite(float(v)) for k, v in r.items() if k not in ('scene', 'arm'))
                or abs(float(r['gain_sum'])-float(r['reverted'])-float(r['split_effect'])) > .001):
            raise ValueError('unbalanced prefix')
        if depth == 6:
            for k in ('valid', 'harm', 'repair', 'deferred', 'gain_sum', 'edited',
                      'drop', 'split', 'keep', 'rejected_birth'):
                if float(r[k]) != float(baseline[k]):
                    raise ValueError('six-layer replay mismatch')


def summaries(rows, depth):
    for arm in ('joint', 'diag'):
        cells = []
        for scene in ('1_desk', '1_xyz'):
            for seed in ('11', '29', '47'):
                group = [r for r in rows if (r['arm'], r['scene'], r['seed']) == (arm, scene, seed)]
                def total(k):
                    return sum(float(r[k]) for r in group)
                valid = int(total('valid'))
                if len(group) != {'1_desk':14, '1_xyz':19}[scene] or valid <= 0:
                    raise ValueError('missing paired group')
                cell = dict(depth=depth, arm=arm, scene=scene, seed=seed, windows=len(group),
                            valid=valid, conditional=total('conditional')/valid,
                            deployed=total('gain_sum')/valid, rollback=total('reverted')/valid,
                            split_effect=total('split_effect')/valid,
                            repair_rate=total('repair')/valid, harm_rate=total('harm')/valid,
                            split_count=int(total('split')), deferred=int(total('deferred')),
                            other_changed=int(total('other_changed')))
                cells.append(cell)
                yield cell
        avg = dict(depth=depth, arm=arm, scene='macro', seed='all')
        for key in cells[0].keys()-avg.keys():
            op = sum if key in ('windows', 'valid', 'split_count', 'deferred', 'other_changed') else mean
            avg[key] = op(r[key] for r in cells)
        yield avg


def report(out):
    reference = read(out.parent/'hard_detail.csv')
    models = read(out/'depth_models.csv')
    previous = {(r['arm'], r['seed']):r for r in read(out/'models.csv')}
    keys = set()
    for row in models:
        depth, arm, seed = int(row['depth']), row['arm'], row['seed']
        if (depth not in (6, 12, 24) or arm not in ('joint', 'diag') or seed not in ('11','29','47')
                or int(row['params']) != 42620965+(depth-6)*7087872 or int(row['steps']) != 576):
            raise ValueError('wrong training design')
        if depth == 6:
            old = previous[arm, seed]
            if old['model_sha256'] != row['model_sha'] or old['steps_sha256'] != row['steps_sha']:
                raise ValueError('six-layer weights or training sample changed')
        keys.add((depth, arm, seed))
    if len(keys) != 18 or len(models) != 18:
        raise ValueError('missing or repeated models')
    summary = []
    for d in (6, 12, 24):
        rows = read(out/f'depth{d}.csv')
        validate(rows, reference, d)
        summary.extend(summaries(rows, d))
    write(out/'depth_summary.csv', summary)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('receipts', 'merge', 'report'))
    p.add_argument('--inputs', type=Path, default=Path('depth'))
    p.add_argument('--out', type=Path, default=Path('results/v3h/learn'))
    p.add_argument('--depth', type=int, choices=(6, 12, 24))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.mode == 'receipts':
        receipts(a.inputs, a.out)
    elif a.mode == 'merge':
        merge(a.inputs, a.out, a.depth)
    else:
        report(a.out)
