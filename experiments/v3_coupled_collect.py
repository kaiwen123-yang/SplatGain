"""Require full paired support for all D5 arms and include the cache provenance."""
from argparse import ArgumentParser
from pathlib import Path
import csv


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def collect(source, base, target):
    control = read(base/'bounded_mapping.csv')
    views = read(base/'bounded_queries.csv')
    summary, ledger, details = [], [], []
    for row in control:
        name = row['sequence'].removeprefix('rgbd_dataset_freiburg')
        tracker = row['arm'].removesuffix('_bounded')
        if tracker not in ['supplied','C0','C2','C7']:
            continue
        d = source/(name+'_'+tracker)
        provenance, = read(d/'provenance.csv')
        trial, = read(d/'bounded/summary.csv')
        queries = read(d/'bounded/views.csv')
        if (trial['sequence'] != row['sequence'] or trial['arm'] != tracker+'_D5'
                or provenance['tracking'] != tracker or provenance['step'] != '32'
                or provenance['input_sha'] == provenance['output_sha']):
            raise ValueError('wrong intervention')
        def support(items):
            return [(v['index'], v['points'], v['status'], v['valid'], v['edge'], v['channels']) for v in items]
        ref = [r for r in views if (r['sequence'],r['arm']) == (row['sequence'],row['arm'])]
        if support(queries) != support(ref) or not ref:
            raise ValueError('change in camera, point count or denominator')
        if any(trial[k] != row[k] for k in ['queries','scored','rays','mean_points']):
            raise ValueError('aggregate mismatch')
        if float(trial['mean_points']) != int(provenance['points']):
            raise ValueError('different Gaussian count')
        ledger.append(provenance)
        summary.append(trial)
        details.extend(queries)
    if len(summary) != 28 or len(details) != 1220:
        raise ValueError('requires four arms per TUM sequence')
    target.mkdir(parents=True, exist_ok=True)
    for file, rows in [('mapping', summary), ('queries', details), ('provenance', ledger)]:
        with (target/(file+'.csv')).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    print(len(summary), len(details))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for k in ['source', 'base', 'target']:
        p.add_argument('--'+k, type=Path, required=True)
    a = p.parse_args()
    collect(a.source, a.base, a.target)
