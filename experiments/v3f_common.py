"""Report the held views that BOTH independently estimated in addition to the full set.

Requires the two private post-seal query files and per-view rows exported
from v3e_measure. The all-view table remains primary. Do not filter on error.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np

from experiments.v3e_measure import FRAMES
from experiments.v3e_paired import aggregate, color, save, ARMS


def paired_query_ids(grids):
    if len(grids) != 2:
        raise ValueError('need two independent query grids')
    available = []
    for table in grids:
        if table.shape != (10204, 4, 4):
            raise ValueError('unexpected grid')
        q = table[list(FRAMES)]
        good = np.isfinite(q).all(axis=(1, 2))
        if not np.all(good | np.isnan(q).all(axis=(1, 2))):
            raise ValueError('incomplete pose')
        available.append(good)
    return [k for k, ok in zip(FRAMES, available[0] & available[1]) if ok]


def summarize(root, path, ids):
    def subset(name):
        with (path/name).open() as f:
            records = list(csv.DictReader(f))
        if [int(v['index']) for v in records] != list(FRAMES):
            raise ValueError('view order or support changed')
        select = set(ids)
        return [{key: float(v) for key, v in row.items()}
                for row in records if int(row['index']) in select]

    for engine in ('gs', 'plane'):
        for arm in ARMS:
            d = aggregate(subset(f'{engine}_{arm}.csv'))
            c = color(subset(f'{engine}_rgb_{arm}.csv'))
            yield dict(case=root, renderer=engine, arm=arm, **{**d, **c})


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--tracks', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    common = paired_query_ids([np.load(args.tracks/f'{a}_views.npy', allow_pickle=False) for a in ARMS])
    save(args.out, list(summarize('all', args.audit, FRAMES))
         + list(summarize('paired_queries', args.audit, common)))
