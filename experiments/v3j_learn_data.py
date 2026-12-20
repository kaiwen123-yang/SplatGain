"""Build train-only action targets from the registered TUM prefixes."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import torch

from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic, register
from experiments.v3i_learn_train import revise
from splatgain.v3h_learn import TRAIN
from splatgain.v3j_learn import average, prepare, view_effect


@torch.no_grad()
def build(root, out, scene):
    torch.set_num_threads(1)
    if scene not in TRAIN:
        raise ValueError('only training scenes allowed')
    data, digests = register(root/'cache')
    salt = TRAIN.index(scene)+1
    source = root/'sources'/f'{scene}.pt'
    archive = torch.load(source, weights_only=True, map_location='cpu')
    with (root/'cache'/scene/'checked.csv').open() as f:
        keys = [int(r['index']) for r in csv.DictReader(f)]
    if set(keys) != set(archive):
        raise ValueError('unregistered source rows')
    items = []
    for index, record in zip(keys, data[salt-1], strict=True):
        for mm in (0, 15, 40):
            x, rev = revise(record['x'], archive[index], index, mm/1000., salt)
            features, props = prepare(x, rev)
            # No future data enters feature or action construction.
            future = [view_effect(x['p'], props, v) for v in record['future'].values()]
            gain, seen = average(future, [1., 1., 1.])
            item = dict(features=features, gain=gain, seen=seen)
            if any(not torch.isfinite(t).all() for t in [*features.values(), gain]):
                raise ValueError('invalid action example')
            items.append(item)
    out.mkdir(exist_ok=True, parents=True)
    atomic(dict(scene=scene, inputs=digests[salt-1], source=file_sha(source), indices=keys,
                items=items, implementation=file_sha(Path('src/splatgain/v3j_learn.py')),
                pipeline=file_sha(Path(__file__))), out/f'{scene}.pt')
    print('complete', scene, len(items), sum(int(v['seen'].sum()) for v in items))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('training'))
    p.add_argument('--scene', choices=TRAIN, required=True)
    a = p.parse_args()
    build(a.root, a.out, a.scene)
